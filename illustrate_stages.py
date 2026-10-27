"""Figures for the TRELLIS pipeline chapter: stage-by-stage intermediates, decoders, timings, parameter counts.

For each prompt it re-runs pipeline.run step by step, snapshotting the sampler's x0-predictions:
  stage 1: sparse-structure flow -> decoder -> occupied 64^3 voxels (3D scatter)
  stage 2: structured-latent flow on the fixed voxels -> Gaussian render (+ PCA of final SLAT features)
  decoders: final SLAT -> gaussian / radiance field / mesh, same camera.
Examples:
  python illustrate_stages.py --model xlarge --tag stages
  python illustrate_stages.py --params-only --params-models base,large,xlarge --tag stages
Results: <out>/<tag>/<idx>_<slug>/{stage1_step*.png, stage2_step*.png, slat_pca.png, dec_*.png, overview.png, stats.json},
<out>/<tag>/summary.json, params.json.
"""
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import argparse
import gc
import json
import math
import re
import sys
import time
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))

SIZES = ("base", "large", "xlarge")
PROMPTS = ["A chair looking like a avocado.", "A wooden horse-drawn carriage with large spoked wheels.",
           "A cute cartoon cat sitting on a cushion.", "A vintage brass telescope on a wooden tripod."]
RES = 512


def resolve_model(name):
    if name in SIZES:
        local = os.path.join(os.environ.get("TRELLIS_MODELS_DIR", ""), f"TRELLIS-text-{name}")
        return local if os.path.exists(os.path.join(local, "pipeline.json")) else f"microsoft/TRELLIS-text-{name}"
    return name


def slugify(text, n=40):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n]


def sync():
    torch.cuda.synchronize()
    return time.time()


def voxel_image(coords, colors=None, res=64, size=RES):
    """Voxel centers as a 3D scatter (z up), fixed view elev 30 / azim 45; default color = height."""
    c = np.asarray(coords, dtype=np.float32)
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    if len(c):
        col = colors if colors is not None else plt.cm.viridis(c[:, 2] / res)
        ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=col, s=4, marker="s", linewidths=0, depthshade=True)
    ax.set_xlim(0, res), ax.set_ylim(0, res), ax.set_zlim(0, res)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=30, azim=45)
    ax.set_axis_off()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def pca_colors(feats):
    x = feats - feats.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    p = x @ vt[:3].T
    lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
    return np.clip((p - lo) / np.maximum(hi - lo, 1e-8), 0, 1)


def save(img, path):
    Image.fromarray(img).save(path)
    return img


def overview(path, title, s1, s2, last, snaps):
    ncol = max(len(snaps), len(last))
    fig, axs = plt.subplots(3, ncol, figsize=(3 * ncol, 9.6), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for i, (k, im) in enumerate(s1):
        axs[0, i].imshow(im), axs[0, i].set_title(f"stage 1, step {k + 1}", fontsize=10)
    for i, (k, im) in enumerate(s2):
        axs[1, i].imshow(im), axs[1, i].set_title(f"stage 2, step {k + 1}", fontsize=10)
    for i, (name, im) in enumerate(last):
        axs[2, i].imshow(im), axs[2, i].set_title(name, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def count_params(pipeline):
    r = {k: sum(p.numel() for p in m.parameters()) for k, m in pipeline.models.items()}
    r["text_encoder_clip"] = sum(p.numel() for p in pipeline.text_cond_model["model"].parameters())
    r["total"] = sum(r.values())
    r["total_flow"] = sum(v for k, v in r.items() if "flow_model" in k)
    return r


def illustrate(pipeline, render_utils, prompt, seed, steps, snaps, d, extr, intr):
    from trellis.modules import sparse as sp
    os.makedirs(d, exist_ok=True)
    st = {"prompt": prompt, "seed": seed, "steps": steps, "snap_steps": snaps}
    tm = {}
    torch.cuda.reset_peak_memory_stats()
    ropt = {"resolution": RES, "bg_color": (0, 0, 0)}
    render = lambda g: render_utils.render_frames(g, extr, intr, ropt, verbose=False)
    sp_params = {"steps": steps}

    t = sync()
    cond = pipeline.get_cond([prompt])
    tm["text_cond_s"] = sync() - t

    # stage 1, same as sample_sparse_structure but keeping pred_x_0
    torch.manual_seed(seed)
    fm = pipeline.models["sparse_structure_flow_model"]
    noise = torch.randn(1, fm.in_channels, fm.resolution, fm.resolution, fm.resolution).to(pipeline.device)
    t = sync()
    r1 = pipeline.sparse_structure_sampler.sample(fm, noise, **cond, **{**pipeline.sparse_structure_sampler_params, **sp_params},
                                                  verbose=False)
    tm["stage1_sampling_s"] = sync() - t
    dec = pipeline.models["sparse_structure_decoder"]
    t = sync()
    coords = torch.argwhere(dec(r1.samples) > 0)[:, [0, 2, 3, 4]].int()
    tm["stage1_decode_s"] = sync() - t
    np.save(os.path.join(d, "coords.npy"), coords.cpu().numpy())
    s1, st["stage1_voxels"] = [], {}
    for k in snaps:
        o = torch.argwhere(dec(r1.pred_x_0[k]) > 0)[:, 2:].cpu().numpy()
        st["stage1_voxels"][k] = int(len(o))
        s1.append((k, save(voxel_image(o), os.path.join(d, f"stage1_step{k}.png"))))
    st["stage1_voxels_final"] = int(coords.shape[0])

    # stage 2, same as sample_slat but keeping pred_x_0
    fm2 = pipeline.models["slat_flow_model"]
    noise2 = sp.SparseTensor(feats=torch.randn(coords.shape[0], fm2.in_channels).to(pipeline.device), coords=coords)
    t = sync()
    r2 = pipeline.slat_sampler.sample(fm2, noise2, **cond, **{**pipeline.slat_sampler_params, **sp_params}, verbose=False)
    tm["stage2_sampling_s"] = sync() - t
    std = torch.tensor(pipeline.slat_normalization["std"])[None].to(pipeline.device)
    mean = torch.tensor(pipeline.slat_normalization["mean"])[None].to(pipeline.device)
    unnorm = lambda x: x * std + mean
    s2 = []
    for k in snaps:
        g = pipeline.decode_slat(unnorm(r2.pred_x_0[k]), ["gaussian"])["gaussian"][0]
        s2.append((k, save(render(g)["color"][0], os.path.join(d, f"stage2_step{k}.png"))))
        del g
    slat = unnorm(r2.samples)
    last = []
    pca = voxel_image(coords[:, 1:].cpu().numpy(), pca_colors(slat.feats.float().cpu().numpy()))
    last.append(("SLAT features (PCA)", save(pca, os.path.join(d, "slat_pca.png"))))

    for fmt, name in (("gaussian", "Gaussian splats"), ("radiance_field", "Radiance field"), ("mesh", "Mesh (normals)")):
        try:
            t = sync()
            out = pipeline.decode_slat(slat, [fmt])[fmt][0]
            tm[f"decode_{fmt}_s"] = sync() - t
            if fmt == "gaussian":
                st["num_gaussians"] = int(out.get_xyz.shape[0])
                last.append((name, save(render(out)["color"][0], os.path.join(d, "dec_gaussian.png"))))
            elif fmt == "radiance_field":
                st["radiance_field_class"] = type(out).__name__
                last.append((name, save(render(out)["color"][0], os.path.join(d, "dec_radiance.png"))))
            else:
                st["mesh_vertices"], st["mesh_faces"] = int(out.vertices.shape[0]), int(out.faces.shape[0])
                last.append((name, save(render(out)["normal"][0], os.path.join(d, "dec_mesh_normal.png"))))
            del out
        except Exception as e:
            st[f"{fmt}_error"] = f"{type(e).__name__}: {e}"
            print(f"  {fmt} failed: {st[f'{fmt}_error']}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
    st["timings_s"] = {k: round(v, 3) for k, v in tm.items()}
    st["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    overview(os.path.join(d, "overview.png"), prompt, s1, s2, last, snaps)
    json.dump(st, open(os.path.join(d, "stats.json"), "w"), indent=2)
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="xlarge", help="base | large | xlarge | HF repo | local folder")
    p.add_argument("--prompts", help="text file, one prompt per line (default: 4 built-in prompts)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--snap", default="0,1,2,4,24", help="sampler step indices to snapshot")
    p.add_argument("--params-only", action="store_true", help="only count parameters of --params-models")
    p.add_argument("--params-models", default="base,large,xlarge")
    p.add_argument("--tag", default="stages")
    p.add_argument("--out", default=os.environ.get("OUTPUT_DIR", "outputs"))
    a = p.parse_args()

    out = os.path.join(a.out, a.tag)
    os.makedirs(out, exist_ok=True)
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import render_utils

    if a.params_only:
        params = {}
        for m in a.params_models.split(","):
            pipeline = TrellisTextTo3DPipeline.from_pretrained(resolve_model(m))
            params[m] = count_params(pipeline)
            print(f"{m}: flow {params[m]['total_flow'] / 1e6:.1f}M, total {params[m]['total'] / 1e6:.1f}M", flush=True)
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
        json.dump(params, open(os.path.join(out, "params.json"), "w"), indent=2)
        return

    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip() and not l.startswith("#")] if a.prompts else PROMPTS
    snaps = sorted({k for k in map(int, a.snap.split(",")) if 0 <= k < a.steps})
    print(f"{a.tag}: {len(prompts)} prompts, snaps {snaps} | {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    pipeline = TrellisTextTo3DPipeline.from_pretrained(resolve_model(a.model))
    pipeline.cuda()
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    json.dump({a.model: count_params(pipeline)}, open(os.path.join(out, "params.json"), "w"), indent=2)

    extr, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([math.pi / 4], [math.pi / 6], 2, 40)
    summary = {"model": a.model, "seed": a.seed, "steps": a.steps, "snap_steps": snaps, "prompts": []}
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            d = os.path.join(out, f"{i:02d}_{slugify(prompt)}")
            print(f"[{i + 1}/{len(prompts)}] {prompt}", flush=True)
            try:
                st = illustrate(pipeline, render_utils, prompt, a.seed, a.steps, snaps, d, extr, intr)
                st["ok"] = True
                print(f"  voxels {st['stage1_voxels_final']}, {st['timings_s']}, vram {st['peak_vram_gb']} GB", flush=True)
            except Exception as e:
                st = {"prompt": prompt, "ok": False, "error": f"{type(e).__name__}: {e}"}
                traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            summary["prompts"].append(st)
            json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(f"DONE {a.tag}: {sum(s['ok'] for s in summary['prompts'])}/{len(prompts)} ok, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
