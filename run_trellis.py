"""Text-to-3D with TRELLIS: one GLB + PLY + turntable videos + preview per prompt.

Usage: python run_trellis.py --model microsoft/TRELLIS-text-xlarge --prompts prompts.txt
"""
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")  # flash-attn has no wheels for this image
os.environ.setdefault("SPCONV_ALGO", "native")      # skip spconv's start-up benchmarking
# cumm/spconv misdetect a pip install as "editable" and try to JIT-rebuild their bundled core: use the prebuilt one
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import argparse
import json
import re
import sys
import time
import traceback

import imageio
import numpy as np
import torch

# kaolin/rembg stand-ins, appended last so real installs of those packages still win
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))


def slugify(text, n=40):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("TRELLIS_MODEL", "microsoft/TRELLIS-text-xlarge"),
                   help="HF repo or local folder with pipeline.json")
    p.add_argument("--prompts", default="prompts.txt")
    p.add_argument("--limit", type=int, default=0, help="only the first N prompts (0 = all)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=0, help="sampler steps for both stages (0 = model default, 25)")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--texture", type=int, default=1024)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--out", default=os.path.join(os.environ.get("OUTPUT_DIR", "outputs"), "results"))
    a = p.parse_args()

    print(f"torch {torch.__version__} cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)} "
          f"| {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB", flush=True)

    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import render_utils, postprocessing_utils

    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip() and not l.startswith("#")]
    if a.limit:
        prompts = prompts[:a.limit]
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    pipeline = TrellisTextTo3DPipeline.from_pretrained(a.model)
    pipeline.cuda()
    load_s = time.time() - t0
    print(f"loaded {a.model} in {load_s:.0f}s", flush=True)

    sampler = {"steps": a.steps} if a.steps else {}
    summary = {"model": a.model, "gpu": torch.cuda.get_device_name(0), "load_s": round(load_s, 1),
               "seed": a.seed, "steps": a.steps or 25, "results": []}
    for i, prompt in enumerate(prompts):
        name = f"{i:02d}_{slugify(prompt)}"
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        rec = {"prompt": prompt, "dir": name}
        print(f"\n[{i + 1}/{len(prompts)}] {prompt}", flush=True)
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            out = pipeline.run(prompt, seed=a.seed, formats=["gaussian", "mesh"],
                               sparse_structure_sampler_params=sampler, slat_sampler_params=sampler)
            torch.cuda.synchronize()
            rec["generate_s"] = round(time.time() - t, 1)

            t = time.time()
            glb = postprocessing_utils.to_glb(out["gaussian"][0], out["mesh"][0], simplify=0.95,
                                              texture_size=a.texture, verbose=False)
            glb.export(os.path.join(d, "model.glb"))
            out["gaussian"][0].save_ply(os.path.join(d, "gaussian.ply"))
            rec["export_s"] = round(time.time() - t, 1)

            if not a.no_video:
                t = time.time()
                color = render_utils.render_video(out["gaussian"][0], num_frames=a.frames)["color"]
                normal = render_utils.render_video(out["mesh"][0], num_frames=a.frames)["normal"]
                imageio.mimsave(os.path.join(d, "gaussian_color.mp4"), color, fps=30)
                imageio.mimsave(os.path.join(d, "mesh_normal.mp4"), normal, fps=30)
                idx = np.linspace(0, len(color), 4, endpoint=False).astype(int)
                preview = np.concatenate([np.concatenate([color[j] for j in idx], 1),
                                          np.concatenate([normal[j] for j in idx], 1)], 0)
                imageio.imwrite(os.path.join(d, "preview.png"), preview)
                rec["render_s"] = round(time.time() - t, 1)

            rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            rec["mesh_faces"] = int(getattr(out["mesh"][0], "faces", torch.empty(0)).shape[0])
            rec["num_gaussians"] = int(out["gaussian"][0].get_xyz.shape[0])
            rec["ok"] = True
            print(json.dumps(rec), flush=True)
        except Exception as e:
            rec.update(ok=False, error=f"{type(e).__name__}: {e}")
            traceback.print_exc()
        summary["results"].append(rec)
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, ensure_ascii=False)
        torch.cuda.empty_cache()

    ok = sum(r["ok"] for r in summary["results"])
    print(f"\nDONE {ok}/{len(prompts)} prompts ok, total {time.time() - t0:.0f}s -> {a.out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
