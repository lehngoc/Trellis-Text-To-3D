"""Batch text-to-3D generation with TRELLIS + CLIP-score evaluation.

CLIP score follows the TRELLIS paper (App. C.1(c), prompt alignment): render 8 views of each generated asset
(yaw every 45 deg, pitch 30 deg, radius 2, FoV 40 deg), average the cosine similarity between the CLIP image
features and the CLIP text feature of its prompt, times 100. The paper does not name the CLIP variant;
ViT-L/14 (TRELLIS's own text encoder) is used here.

Examples:
  python run_experiment.py --toys4k data/toys4k_eval.csv --model xlarge --tag e1_xlarge
  python run_experiment.py --toys4k data/toys4k_eval.csv --n 100 --steps 10 --tag e3_steps10
  python run_experiment.py --prompts data/prompts_e5.txt --seeds 1,2,3,4 --save-assets 1000 --tag e5
  python run_experiment.py --toys4k data/toys4k_eval.csv --via-image --subset 500 --tag e4_via_image   # text -> SDXL -> image-to-3D
  python run_experiment.py --toys4k data/toys4k_eval.csv --subset 1250 --save-views --views-cams gt_cams.json --tag fd_xlarge  # for fd_eval.py
Results: <out>/<tag>/results.jsonl (one line per asset), summary.json, thumbs/*.jpg (8-view grids).
"""
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import argparse
import json
import math
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict

import imageio
import numpy as np
import torch
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))

SIZES = ("base", "large", "xlarge")


def resolve_model(name):
    if name in SIZES:
        local = os.path.join(os.environ.get("TRELLIS_MODELS_DIR", ""), f"TRELLIS-text-{name}")
        return local if os.path.exists(os.path.join(local, "pipeline.json")) else f"microsoft/TRELLIS-text-{name}"
    return name


def load_items(a):
    """[(id, group, prompt)] from a Toys4k caption CSV or a text file of 'group | prompt' lines."""
    if a.toys4k:
        import pandas as pd
        df = pd.read_csv(a.toys4k)
        if "caption" in df.columns:  # toys4k_eval.csv: one caption already chosen per object (id, category, caption)
            items = list(df[["id", "category", "caption"]].itertuples(index=False, name=None))
        else:  # full Toys4k.csv from JeffreyXiang/TRELLIS-500K (too big to ship inside a Kaggle script kernel)
            df = df[df["captions"].notna()].sort_values("file_identifier").reset_index(drop=True)  # 3180 of 3229
            rng = random.Random(a.caption_seed)  # one fixed caption per object, same for every run
            items = []
            for _, r in df.iterrows():
                caps = json.loads(r["captions"])
                pick = {"random": lambda: rng.choice(caps), "longest": lambda: caps[0], "shortest": lambda: caps[-1]}
                items.append((r["file_identifier"].split("/")[1], r["file_identifier"].split("/")[0], pick[a.caption]()))
        if a.subset:  # evenly spread subset across categories, stable for any --n <= subset
            idx = list(range(len(items)))
            random.Random(0).shuffle(idx)
            items = [items[i] for i in sorted(idx[:a.subset])]
    else:
        items = []
        for i, line in enumerate(l.strip() for l in open(a.prompts, encoding="utf-8")):
            if not line or line.startswith("#"):
                continue
            group, prompt = [s.strip() for s in line.split("|", 1)] if "|" in line else ("all", line)
            items.append((f"p{i:03d}", group, prompt))
    return items[a.offset:a.offset + a.n] if a.n else items[a.offset:]


class ClipScorer:
    def __init__(self, name):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(name).half().cuda().eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def __call__(self, images, text):
        inp = self.proc(text=[text], images=[Image.fromarray(im) for im in images], return_tensors="pt",
                        padding=True, truncation=True, max_length=77)
        o = self.model(input_ids=inp["input_ids"].cuda(), attention_mask=inp["attention_mask"].cuda(),
                       pixel_values=inp["pixel_values"].cuda().half())
        img, txt = o.image_embeds.float(), o.text_embeds.float()
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        return float((img @ txt.T).mean() * 100)


def grid(images, size):
    ims = [np.asarray(Image.fromarray(im).resize((size, size), Image.BICUBIC)) for im in images]
    half = len(ims) // 2
    return np.concatenate([np.concatenate(ims[:half], 1), np.concatenate(ims[half:], 1)], 0)


def summarize(path_jsonl, meta):
    rows = [json.loads(l) for l in open(path_jsonl, encoding="utf-8")]
    ok = [r for r in rows if r.get("ok")]
    by_group = defaultdict(list)
    for r in ok:
        by_group[r["group"]].append(r["clip"])
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None
    return {**meta, "n_done": len(rows), "n_ok": len(ok), "clip_mean": mean([r["clip"] for r in ok]),
            "clip_std": round(float(np.std([r["clip"] for r in ok])), 3) if ok else None,
            "generate_s_mean": mean([r["generate_s"] for r in ok]),
            "t2i_s_mean": mean([r["t2i_s"] for r in ok if "t2i_s" in r]),
            "peak_vram_gb_max": max((r["peak_vram_gb"] for r in ok), default=None),
            "clip_by_group": {g: {"n": len(v), "clip_mean": mean(v)} for g, v in sorted(by_group.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="xlarge", help="base | large | xlarge | HF repo | local folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--toys4k", help="CSV with file_identifier,captions (JeffreyXiang/TRELLIS-500K Toys4k.csv)")
    src.add_argument("--prompts", help="text file, one 'group | prompt' per line")
    p.add_argument("--caption", choices=["random", "longest", "shortest"], default="random")
    p.add_argument("--caption-seed", type=int, default=0)
    p.add_argument("--subset", type=int, default=0, help="Toys4k: fixed random subset of this size first")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=0, help="number of items (0 = all)")
    p.add_argument("--seeds", default="1", help="comma-separated generation seeds")
    p.add_argument("--steps", type=int, default=0, help="sampler steps, both stages (0 = model default 25)")
    p.add_argument("--cfg", type=float, default=0, help="cfg strength, both stages (0 = model default 7.5)")
    p.add_argument("--save-assets", type=int, default=0, help="also export GLB + full-size views for the first N items")
    p.add_argument("--save-views", action="store_true", help="also save the 4 paper FD/KD views (yaw 0/90/180/270)")
    p.add_argument("--views-cams", help="JSON {id: [{view,yaw,pitch,r,fov}]} (prepare_gt.py): with --save-views, render "
                   "these GT-matched cameras for listed ids -> views/<id>_s<seed>_v<view>.png (others: 4 fixed views)")
    p.add_argument("--ids-file", help="restrict items to the ids listed in this file (one per line), e.g. for smoke runs")
    p.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long (resume later)")
    p.add_argument("--via-image", action="store_true",
                   help="text -> SDXL image -> TRELLIS-image (the route the TRELLIS authors recommend); "
                        "CLIP is still scored against the original prompt")
    p.add_argument("--t2i-template", default="{prompt} A single object, centered, full view, "
                                             "plain white background, studio lighting, 3D render.")
    p.add_argument("--t2i-steps", type=int, default=30)
    p.add_argument("--t2i-guidance", type=float, default=7.0)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default=os.environ.get("OUTPUT_DIR", "outputs"))
    a = p.parse_args()

    out = os.path.join(a.out, a.tag)
    os.makedirs(os.path.join(out, "thumbs"), exist_ok=True)
    if a.save_views:
        os.makedirs(os.path.join(out, "views"), exist_ok=True)
    res_path = os.path.join(out, "results.jsonl")
    prev = os.path.join(os.environ.get("RESUME_DIR", ""), a.tag, "results.jsonl")
    if os.environ.get("RESUME_DIR") and os.path.exists(prev) and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
    done = set()
    if os.path.exists(res_path):
        done = {f"{r['id']}|{r['seed']}" for r in map(json.loads, open(res_path, encoding="utf-8")) if r.get("ok")}

    items = load_items(a)
    if a.ids_file:
        keep = {l.strip() for l in open(a.ids_file, encoding="utf-8") if l.strip()}
        items = [it for it in items if it[0] in keep]
    cams = json.load(open(a.views_cams, encoding="utf-8")) if a.views_cams else {}
    seeds = [int(s) for s in a.seeds.split(",")]
    todo = [(it, s) for it in items for s in seeds if f"{it[0]}|{s}" not in done]
    if a.via_image:
        model_path = os.environ.get("TRELLIS_IMAGE_MODEL", "JeffreyXiang/TRELLIS-image-large")
        sdxl_path = os.environ.get("TRELLIS_SDXL", "stabilityai/stable-diffusion-xl-base-1.0")
    else:
        model_path = resolve_model(a.model)
    meta = {"tag": a.tag, "model": "image-large via SDXL" if a.via_image else a.model, "model_path": model_path,
            "source": a.toys4k or a.prompts,
            "caption": a.caption if a.toys4k else None, "n_items": len(items), "seeds": seeds,
            "steps": a.steps or "model default", "cfg": a.cfg or "model default",
            "clip_scorer": "openai/clip-vit-large-patch14",
            "protocol": "8 views, yaw k*45deg, pitch 30deg, r=2, fov 40, 512px, black bg; mean cos*100"}
    if a.via_image:
        meta.update(t2i="SDXL base 1.0 fp16", t2i_template=a.t2i_template, t2i_steps=a.t2i_steps,
                    t2i_guidance=a.t2i_guidance)
    print(f"{a.tag}: {len(items)} items x {len(seeds)} seeds, {len(done)} done, {len(todo)} to go | "
          f"{torch.cuda.get_device_name(0)}", flush=True)

    from trellis.pipelines import TrellisImageTo3DPipeline, TrellisTextTo3DPipeline
    from trellis.utils import render_utils, postprocessing_utils

    t0 = time.time()
    if a.via_image:
        # DINOv2's hub code calls xformers attention in fp32, which has no kernel on sm_120 (Blackwell);
        # this switch only affects DINOv2 — TRELLIS calls xformers itself, in fp16
        os.environ["XFORMERS_DISABLED"] = "1"
        from diffusers import StableDiffusionXLPipeline
        sdxl = StableDiffusionXLPipeline.from_pretrained(sdxl_path, torch_dtype=torch.float16, variant="fp16").to("cuda")
        sdxl.set_progress_bar_config(disable=True)
        pipeline = TrellisImageTo3DPipeline.from_pretrained(model_path)
    else:
        pipeline = TrellisTextTo3DPipeline.from_pretrained(model_path)
    pipeline.cuda()
    scorer = ClipScorer(os.environ.get("TRELLIS_TEXT_COND_MODEL", "openai/clip-vit-large-patch14"))
    meta["load_s"] = round(time.time() - t0, 1)
    print(f"loaded in {meta['load_s']}s", flush=True)

    sampler = {**({"steps": a.steps} if a.steps else {}), **({"cfg_strength": a.cfg} if a.cfg else {})}
    yaws = [k * math.pi / 4 for k in range(8)]
    extr, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, [math.pi / 6] * 8, 2, 40)
    vyaws = [0, 90, 180, 270]
    vextr, vintr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([math.radians(y) for y in vyaws],
                                                                         [math.pi / 6] * 4, 2, 40)
    asset_ids = {it[0] for it in items[:a.save_assets]}

    t_loop = time.time()
    with open(res_path, "a", encoding="utf-8") as f:
        for k, ((iid, group, prompt), seed) in enumerate(todo):
            if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
                print(f"time budget reached after {k} items; resume with --resume-from", flush=True)
                break
            rec = {"id": iid, "group": group, "seed": seed, "prompt": prompt}
            try:
                torch.cuda.reset_peak_memory_stats()
                save = iid in asset_ids
                name = f"{iid}_s{seed}"
                cond = prompt
                if a.via_image:
                    t = time.time()
                    cond = sdxl(a.t2i_template.format(prompt=prompt.rstrip(".") + "."), num_inference_steps=a.t2i_steps,
                                guidance_scale=a.t2i_guidance,
                                generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                    rec["t2i_s"] = round(time.time() - t, 2)
                    cond.resize((256, 256), Image.BICUBIC).save(os.path.join(out, "thumbs", f"{name}_img.jpg"), quality=85)
                t = time.time()
                outp = pipeline.run(cond, seed=seed, formats=["gaussian", "mesh"] if save else ["gaussian"],
                                    sparse_structure_sampler_params=sampler, slat_sampler_params=sampler)
                torch.cuda.synchronize()
                rec["generate_s"] = round(time.time() - t, 2)
                views = render_utils.render_frames(outp["gaussian"][0], extr, intr,
                                                   {"resolution": 512, "bg_color": (0, 0, 0)}, verbose=False)["color"]
                rec["clip"] = round(scorer(views, prompt), 3)
                rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                rec["num_gaussians"] = int(outp["gaussian"][0].get_xyz.shape[0])
                Image.fromarray(grid(views, 192)).save(os.path.join(out, "thumbs", f"{name}.jpg"), quality=85)
                if a.save_views:
                    if iid in cams:  # GT-matched cameras (same yaw/pitch/r/fov as the real Toys4K views) instead of the 4 fixed ones
                        c = cams[iid]
                        ce, ci = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
                            [v["yaw"] for v in c], [v["pitch"] for v in c], [v["r"] for v in c], [v["fov"] for v in c])
                        vv = render_utils.render_frames(outp["gaussian"][0], ce, ci,
                                                        {"resolution": 512, "bg_color": (0, 0, 0)}, verbose=False)["color"]
                        for v, im in zip(c, vv):
                            imageio.imwrite(os.path.join(out, "views", f"{name}_v{v['view']}.png"), im)
                    else:
                        vv = render_utils.render_frames(outp["gaussian"][0], vextr, vintr,
                                                        {"resolution": 512, "bg_color": (0, 0, 0)}, verbose=False)["color"]
                        for y, im in zip(vyaws, vv):
                            imageio.imwrite(os.path.join(out, "views", f"{name}_y{y}.png"), im)
                if save:
                    d = os.path.join(out, "assets", name)
                    os.makedirs(d, exist_ok=True)
                    imageio.imwrite(os.path.join(d, "views.png"), grid(views, 512))
                    glb = postprocessing_utils.to_glb(outp["gaussian"][0], outp["mesh"][0], simplify=0.95,
                                                      texture_size=1024, verbose=False)
                    glb.export(os.path.join(d, "model.glb"))
                rec["ok"] = True
            except Exception as e:
                rec.update(ok=False, error=f"{type(e).__name__}: {e}")
                traceback.print_exc()
                torch.cuda.empty_cache()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo) - 1:
                rate = (time.time() - t_loop) / (k + 1)
                print(f"[{k + 1}/{len(todo)}] clip={rec.get('clip')} gen={rec.get('generate_s')}s "
                      f"| {rate:.1f}s/item, eta {rate * (len(todo) - k - 1) / 60:.0f} min | {prompt[:60]}", flush=True)
                json.dump(summarize(res_path, meta), open(os.path.join(out, "summary.json"), "w"), indent=2)

    s = summarize(res_path, meta)
    s["wall_s"] = round(time.time() - t0, 1)
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2, ensure_ascii=False)
    print(f"DONE {a.tag}: {s['n_ok']}/{len(items) * len(seeds)} ok, CLIP {s['clip_mean']} +- {s['clip_std']}, "
          f"gen {s['generate_s_mean']}s, wall {s['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
