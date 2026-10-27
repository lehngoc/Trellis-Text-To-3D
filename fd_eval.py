"""FD_dinov2 / KD_dinov2 (+ optional CLIP score on the same views) between real Toys4K renders and generated renders.

Protocol (TRELLIS App. C.1, dgm-eval style): DINOv2 ViT-L/14 CLS feature of 224px ImageNet-normalized images (RGBA composited on
black, bicubic resize), FD = Frechet distance of the Gaussians, KD = unbiased MMD^2 with polynomial kernel (degree 3, gamma 1/d,
coef0 1) averaged over 100 random subsets of min(1000, n) images; KD reported x100. Only ids present in the real set AND in
every fake set are used. Real views: <id>_v<NNN>.png (prepare_gt.py); fake views: <id>_s<seed>_v<NNN>.png (run_experiment.py).
  python fd_eval.py --real gt_views --fake base=outputs/fd_base large=outputs/fd_large --out fd.json \\
         [--captions data/toys4k_eval.csv --clip-model PATH] [--boot 200]
Needs TORCH_HOME with the cached torch.hub dinov2_vitl14 (offline) and a GPU (CPU works, slowly).
"""
import os

os.environ["XFORMERS_DISABLED"] = "1"  # xformers fp32 has no kernel on sm_120; dinov2 falls back to plain attention

import argparse
import json
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))  # kaolin/rembg stand-ins
REAL_RE = re.compile(r"^(.+)_v(\d{3})\.png$")
FAKE_RE = re.compile(r"^(.+)_s\d+_v(\d{3})\.png$")
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def scan(d, rx):
    """{id: [paths sorted by view]} for files in d (or d/views) matching rx."""
    d = os.path.join(d, "views") if os.path.isdir(os.path.join(d, "views")) else d
    out = defaultdict(list)
    for f in sorted(os.listdir(d)):
        m = rx.match(f)
        if m:
            out[m.group(1)].append(os.path.join(d, f))
    return dict(out)


def load_rgb(path):
    """uint8 HxWx3, RGBA composited over black."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        a = np.asarray(im).astype(np.float32)
        return (a[..., :3] * a[..., 3:] / 255).round().astype(np.uint8)
    return np.asarray(im.convert("RGB"))


class DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.fromarray(load_rgb(self.paths[i])).resize((224, 224), Image.BICUBIC)
        x = (np.asarray(im, np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1))


@torch.no_grad()
def features(model, paths, dev, bs=64):
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=bs, num_workers=4)
    return torch.cat([model(x.to(dev)).float().cpu() for x in dl]).double()


def _psd_sqrt(s):
    w, v = torch.linalg.eigh(s)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def frechet(f1, f2):
    """FD via tr sqrt(S1 S2) = sum sqrt(eig(S1^1/2 S2 S1^1/2)) (float64, torch; stable and fast)."""
    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = torch.cov(f1.T), torch.cov(f2.T)
    a = _psd_sqrt(s1)
    tr = torch.linalg.eigvalsh(a @ s2 @ a).clamp_min(0).sqrt().sum()
    return float(((m1 - m2) ** 2).sum() + s1.trace() + s2.trace() - 2 * tr)


def frechet_sqrtm(f1, f2):
    """Reference FD with scipy.linalg.sqrtm (as in pytorch-fid)."""
    from scipy import linalg
    a, b = f1.numpy(), f2.numpy()
    m1, m2, s1, s2 = a.mean(0), b.mean(0), np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cs).all():
        off = np.eye(s1.shape[0]) * 1e-6
        cs = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(cs):
        if not np.allclose(np.diagonal(cs).imag, 0, atol=1e-3):
            print(f"warning: sqrtm imaginary part {np.abs(cs.imag).max():.3g}", flush=True)
        cs = cs.real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(cs))


def mmd2_unbiased(x, y, degree=3, coef0=1.0):
    d = x.shape[1]
    kxx, kyy, kxy = ((a @ b.T / d + coef0) ** degree for a, b in ((x, x), (y, y), (x, y)))
    m, n = len(x), len(y)
    return float((kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diag().sum()) / (n * (n - 1))
                 - 2 * kxy.mean())


def kernel_distance(f1, f2, n_subsets=100, subset=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = min(subset, len(f1), len(f2))
    vals = [mmd2_unbiased(f1[torch.randperm(len(f1), generator=g)[:m]], f2[torch.randperm(len(f2), generator=g)[:m]])
            for _ in range(n_subsets)]
    return float(np.mean(vals)), float(np.std(vals))


def bootstrap_fd(fr, ff, owner_r, owner_f, ids, n_boot, seed=0):
    """bootstrap (ci95, mean, std) of FD resampling objects (ids) with replacement; real and fake of the same object move together."""
    rng = np.random.RandomState(seed)
    ir, i_f = defaultdict(list), defaultdict(list)
    for k, o in enumerate(owner_r):
        ir[o].append(k)
    for k, o in enumerate(owner_f):
        i_f[o].append(k)
    vals = []
    for _ in range(n_boot):
        pick = [ids[j] for j in rng.randint(0, len(ids), len(ids))]
        vals.append(frechet(fr[sum((ir[o] for o in pick), [])], ff[sum((i_f[o] for o in pick), [])]))
    return {"ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "mean": float(np.mean(vals)),
            "std": float(np.std(vals))}  # duplicates in a resample inflate FD (small-sample bias): use std / the shift, not ci95 as-is


def clip_scores(scorer, paths_by_id, caps):
    """{id: mean over its views of cos(image, caption) * 100} (ClipScorer averages the views)."""
    return {i: scorer([load_rgb(p) for p in ps], caps[i]) for i, ps in paths_by_id.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True, help="dir with <id>_v<NNN>.png (prepare_gt.py gt_views)")
    p.add_argument("--fake", nargs="+", required=True, help="name=dir (run_experiment.py output dir or its views/)")
    p.add_argument("--out", default="fd.json")
    p.add_argument("--captions", help="data/toys4k_eval.csv (id,category,caption): also compute CLIP score on the same views")
    p.add_argument("--clip-model", default=os.environ.get("TRELLIS_TEXT_COND_MODEL", "openai/clip-vit-large-patch14"))
    p.add_argument("--boot", type=int, default=200, help="bootstrap resamples for the FD 95%% CI (0 = skip)")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    real = scan(a.real, REAL_RE)
    fakes = {}
    for spec in a.fake:
        name, d = spec.split("=", 1)
        fakes[name] = scan(d, FAKE_RE)
    common = sorted(set(real).intersection(*[set(v) for v in fakes.values()]))
    print(f"real ids {len(real)} | " + " | ".join(f"{n} ids {len(v)}" for n, v in fakes.items()) +
          f" | common {len(common)}", flush=True)
    assert common, "no ids in common between real and fake sets"
    res = {"n_real_ids": len(real), "n_common_ids": len(common), "sets": {}}

    t0 = time.time()
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(dev).eval()
    flat = lambda d: ([p for i in common for p in d[i]], [i for i in common for _ in d[i]])
    rp, ro = flat(real)
    fr = features(model, rp, dev)
    print(f"real: {len(fr)} images, features {tuple(fr.shape)} ({time.time() - t0:.0f}s)", flush=True)
    gi = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(fr), generator=gi)
    res["real_split_fd"] = frechet(fr[perm[:len(fr) // 2]], fr[perm[len(fr) // 2:]])  # noise floor of FD at this n

    scorer = caps = None
    if a.captions:
        import pandas as pd
        from run_experiment import ClipScorer
        caps = dict(pd.read_csv(a.captions)[["id", "caption"]].itertuples(index=False, name=None))
        scorer = ClipScorer(a.clip_model)
        rclip = clip_scores(scorer, {i: real[i] for i in common}, caps)
        res["real_clip_mean"] = float(np.mean(list(rclip.values())))
        print(f"real CLIP {res['real_clip_mean']:.3f}", flush=True)

    for name, fk in fakes.items():
        fp, fo = flat(fk)
        ff = features(model, fp, dev)
        fd, kd = frechet(fr, ff), kernel_distance(fr, ff)
        r = {"n_real_images": len(fr), "n_fake_images": len(ff), "n_ids": len(common), "fd_dinov2": fd,
             "fd_dinov2_sqrtm": frechet_sqrtm(fr, ff), "kd_dinov2_x100": kd[0] * 100, "kd_dinov2_std_x100": kd[1] * 100}
        if a.boot:
            r["fd_dinov2_boot"] = bootstrap_fd(fr, ff, ro, fo, common, a.boot)
        if scorer:
            c = clip_scores(scorer, {i: fk[i] for i in common}, caps)
            r["clip_mean"] = float(np.mean(list(c.values())))
            r["clip_real_same_ids"] = res["real_clip_mean"]
        res["sets"][name] = r
        print(name, json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
