"""Prepare the real (GT) side of the FD_dinov2 evaluation: 4 Toys4K renders per object + their camera parameters.

Runs in a Kaggle kernel WITH internet (no GPU needed). Streams the HF shards chenzhaiyu/toys4k renders_XX.tar once,
keeps only <sha>/transforms.json and the 4 chosen <sha>/NNN.png of the wanted objects, and also caches DINOv2 ViT-L/14
(torch hub) for the offline GPU run. Outputs in $OUTPUT_DIR (default /kaggle/working):
  gt_views/<id>_v<NNN>.png   gt_cams.json {id: [{view, yaw, pitch, r, fov(deg)}]}   gt_ids.txt   summary.json
  torch/ (TORCH_HOME with DINOv2)   prepare_gt.log (marker, tee of stdout)
Env: GT_SHARDS="00,03" (default all 16), GT_MAX_OBJ=N (smoke: take ANY eval ids found, stop after N, write gt_ids.txt),
     GT_SUBSET=1250 (as run_experiment.py --subset), GT_RETRIES=5.

Camera: Toys4K transforms.json (TRELLIS blender render.py) stores Blender camera-to-world matrices; the camera sits at
(r cos(yb) cos(p), r sin(yb) cos(p), r sin(p)) looking at the origin with +Z up. TRELLIS's render_utils puts it at
r*(sin(y) cos(p), cos(y) cos(p), sin(p)), so y = atan2(x, y_world) = pi/2 - yb; pitch and r are identical. We derive
(yaw, pitch, r) from the c2w translation, so the sign/axis difference cannot leak in.
"""
import argparse
import collections
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/datasets/chenzhaiyu/toys4k/resolve/main/shards/renders_{}.tar"
MEMBER = re.compile(r"(?:^|/)([0-9a-f]{64})/(transforms\.json|\d{3}\.png)$")


def cam_from_c2w(c2w):
    """Blender c2w (4x4) -> (yaw, pitch, r) in the TRELLIS render_utils convention (radians)."""
    t = np.asarray(c2w, dtype=np.float64)[:3, 3]
    r = float(np.linalg.norm(t))
    return math.atan2(t[0], t[1]), math.asin(float(np.clip(t[2] / r, -1, 1))), r


def yaw_dist(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def select_views(cams, k=4, target=math.radians(30), min_yaw_deg=(60, 45, 30, 15, 0)):
    """cams: [(view, yaw, pitch, r, fov_deg)] -> k of them: pitch closest to 30 deg, yaws spread >= 60 deg (relaxed if needed)."""
    order = sorted(cams, key=lambda c: abs(c[2] - target))
    chosen = []
    for thr in min_yaw_deg:
        for c in order:
            if len(chosen) >= k:
                break
            if c not in chosen and all(yaw_dist(c[1], d[1]) >= math.radians(thr) for d in chosen):
                chosen.append(c)
        if len(chosen) >= k:
            break
    return chosen[:k]


def frame_cams(tj, have):
    """transforms.json dict -> candidate cams for frames whose PNG is in `have` (set of 'NNN' stems)."""
    out = []
    for f in tj["frames"]:
        view = os.path.splitext(os.path.basename(f.get("rgb_path") or f["file_path"]))[0]
        if view in have:
            yaw, pitch, r = cam_from_c2w(f["transform_matrix"])
            out.append((view, yaw, pitch, r, math.degrees(f["camera_angle_x"])))
    return out


def load_subset_ids():
    """Ids picked by run_experiment.py --toys4k data/toys4k_eval.csv --subset N (same code path)."""
    sys.path.insert(0, HERE)
    import run_experiment as rx
    a = argparse.Namespace(toys4k=os.path.join(HERE, "data", "toys4k_eval.csv"), subset=int(os.environ.get("GT_SUBSET", 1250)),
                           offset=0, n=0, caption="random", caption_seed=0, prompts=None)
    return [it[0] for it in rx.load_items(a)]


class Counting:
    """File-like over a requests raw stream that counts bytes (for MB/s logging)."""
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        return b


class Tee:
    def __init__(self, *fs):
        self.fs = fs

    def write(self, s):
        for f in self.fs:
            f.write(s)
            f.flush()

    def flush(self):
        for f in self.fs:
            f.flush()


def png_stats(path, stats):
    from PIL import Image
    with Image.open(path) as im:
        stats["mode"][im.mode] += 1
        stats["size"][f"{im.width}x{im.height}"] += 1
        if im.mode == "RGBA":
            stats["alpha_frac"].append(float((np.asarray(im)[..., 3] > 0).mean()))


def stream_shard(shard, wanted, smoke, done, tmp, finalize, max_obj, log):
    import requests
    import tarfile
    r = requests.get(URL.format(shard), stream=True, timeout=(30, 120), headers={"User-Agent": "prepare_gt"})
    r.raise_for_status()
    cnt = Counting(r.raw)
    t0, last, cur, seen = time.time(), 0, None, set()
    with tarfile.open(fileobj=cnt, mode="r|") as tf:
        for m in tf:
            g = MEMBER.search(m.name) if m.isfile() else None
            sha = g.group(1) if g else None
            if cur is not None and sha != cur and cur not in done and sha is not None:
                finalize(cur, False)  # members of one object are contiguous: close the previous one if complete
            if g and (sha in wanted or smoke) and sha not in done:
                if smoke and sha not in wanted:
                    continue
                if max_obj and len(done) + len([s for s in seen if s not in done]) >= max_obj and sha not in seen:
                    continue
                d = os.path.join(tmp, sha)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, g.group(2)), "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                seen.add(sha)
            if sha is not None:
                cur = sha
            if time.time() - last > 30:
                last = time.time()
                log(f"  shard {shard}: {cnt.n / 2**20:.0f} MB read, {cnt.n / 2**20 / (last - t0 + 1e-9):.1f} MB/s, "
                    f"{len(seen)} wanted objs seen, {len(done)} done")
            if max_obj and len(done) >= max_obj:
                break
    for sha in list(seen):
        if sha not in done:
            finalize(sha, True)
    r.close()
    log(f"shard {shard}: done in {time.time() - t0:.0f}s, {cnt.n / 2**20:.0f} MB read, {len(seen)} wanted objs seen")


def cache_dinov2(out):
    os.environ["TORCH_HOME"] = os.path.join(out, "torch")
    os.environ["XFORMERS_DISABLED"] = "1"
    import torch
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
    with torch.no_grad():
        o = m.eval()(torch.zeros(1, 3, 224, 224))
    print(f"dinov2_vitl14 cached under {os.environ['TORCH_HOME']}: params {sum(p.numel() for p in m.parameters())}, "
          f"out {tuple(o.shape)}", flush=True)


def main():
    out = os.environ.get("OUTPUT_DIR", "/kaggle/working")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "prepare_gt.log"), "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logf)
    log = lambda s: print(s, flush=True)
    shards = [s.strip() for s in os.environ.get("GT_SHARDS", ",".join(f"{i:02d}" for i in range(16))).split(",") if s.strip()]
    max_obj = int(os.environ.get("GT_MAX_OBJ", 0))
    smoke = bool(max_obj)
    retries = int(os.environ.get("GT_RETRIES", 5))

    sha_of = dict(l.strip().split(",") for l in open(os.path.join(HERE, "data", "toys4k_sha.csv"), encoding="utf-8").readlines()[1:])
    id_of = {v: k for k, v in sha_of.items()}
    subset = load_subset_ids()
    wanted = {sha_of[i] for i in subset} if not smoke else {sha_of[i] for i in sha_of}
    log(f"subset {len(subset)} ids -> {len(wanted)} sha256 | shards {shards} | smoke={smoke} max_obj={max_obj}")

    views_dir, tmp = os.path.join(out, "gt_views"), os.path.join(out, "_tmp")
    os.makedirs(views_dir, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cams_path = os.path.join(out, "gt_cams.json")
    cams = json.load(open(cams_path)) if os.path.exists(cams_path) else {}
    done = {sha_of[i] for i in cams}  # resume after a crash within the same kernel session
    stats = {"mode": collections.Counter(), "size": collections.Counter(), "alpha_frac": []}
    pitches, yaw_spread = [], []

    def finalize(sha, final):
        d = os.path.join(tmp, sha)
        if not os.path.exists(os.path.join(d, "transforms.json")):
            if final:
                shutil.rmtree(d, ignore_errors=True)
            return
        have = {f[:3] for f in os.listdir(d) if f.endswith(".png")}
        if not final and len(have) < 24:
            return
        tj = json.load(open(os.path.join(d, "transforms.json")))
        c = frame_cams(tj, have)
        sel = select_views(c) if c else []
        if len(sel) < 4 and not final:
            return
        if not sel:
            shutil.rmtree(d, ignore_errors=True)
            return
        iid = id_of[sha]
        for v, *_ in sel:
            dst = os.path.join(views_dir, f"{iid}_v{v}.png")
            shutil.copy(os.path.join(d, f"{v}.png"), dst)
            png_stats(dst, stats)
        cams[iid] = [{"view": v, "yaw": y, "pitch": p, "r": r, "fov": fv} for v, y, p, r, fv in sel]
        pitches.extend(math.degrees(s[2]) for s in sel)
        ys = sorted(s[1] for s in sel)
        yaw_spread.append(min(math.degrees(yaw_dist(a, b)) for i, a in enumerate(ys) for b in ys[i + 1:]))
        done.add(sha)
        shutil.rmtree(d, ignore_errors=True)
        if len(done) % 25 == 0:
            json.dump(cams, open(cams_path, "w"))
            log(f"  {len(done)} objects done")

    cache_dinov2(out)
    t0 = time.time()
    for shard in shards:
        for attempt in range(1, retries + 1):
            try:
                stream_shard(shard, wanted, smoke, done, tmp, finalize, max_obj, log)
                break
            except Exception as e:  # network drop: restart the stream; finished objects are skipped by `done`
                log(f"shard {shard} attempt {attempt}/{retries} failed: {type(e).__name__}: {e}")
                if attempt == retries:
                    raise
                time.sleep(10 * attempt)
        if (max_obj and len(done) >= max_obj) or (not smoke and wanted <= done):
            log("all wanted objects found, skipping remaining shards")
            break

    json.dump(cams, open(cams_path, "w"))
    open(os.path.join(out, "gt_ids.txt"), "w").write("\n".join(sorted(cams)) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    missing = [] if smoke else sorted(i for i in subset if i not in cams)
    pa = np.array(pitches) if pitches else np.zeros(1)
    summary = {"smoke": smoke, "shards": shards, "n_wanted": len(subset), "n_found": len(cams), "n_missing": len(missing),
               "missing_ids": missing[:50], "n_views": int(sum(len(v) for v in cams.values())),
               "pitch_deg": {"mean": float(pa.mean()), "std": float(pa.std()), "min": float(pa.min()), "max": float(pa.max())},
               "min_yaw_gap_deg_mean": float(np.mean(yaw_spread)) if yaw_spread else None,
               "png_mode": dict(stats["mode"]), "png_size": dict(stats["size"]),
               "alpha_coverage_mean": float(np.mean(stats["alpha_frac"])) if stats["alpha_frac"] else None,
               "wall_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    log(json.dumps(summary, indent=2))
    log(f"DONE prepare_gt: {len(cams)} objects, {summary['n_views']} views")


if __name__ == "__main__":
    main()
