#!/bin/bash
# FD_dinov2 / KD_dinov2 / CLIP evaluation of TRELLIS text-to-3D on Toys4K (needs: source scripts/install_offline_fd.sh; run: bash scripts/run_fd.sh).
# Env: MODELS (default base,large,xlarge), SMOKE=1 (items = $GT_DIR/gt_ids.txt from a GT_MAX_OBJ smoke prepare_gt run),
#      IDS_FILE (explicit ids file), N (limit items; ignored when IDS_FILE/SMOKE), BOOT (bootstrap resamples, default 200).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"  # repo root (this script lives in scripts/)
OUT=${OUTPUT_DIR:-outputs}; mkdir -p "$OUT"
[ -n "${SMOKE:-}" ] && IDS_FILE=$GT_DIR/gt_ids.txt
if [ -n "${IDS_FILE:-}" ]; then SEL=(--ids-file "$IDS_FILE"); else SEL=(--subset 1250 ${N:+--n $N}); fi
FAKE=()
for m in $(echo "${MODELS:-base,large,xlarge}" | tr ',' ' '); do
  if [ -n "${RESUME_DIR:-}" ] && [ -d "$RESUME_DIR/fd_$m/views" ]; then  # run_experiment resumes results.jsonl, views come along
    mkdir -p "$OUT/fd_$m/views" && cp -rn "$RESUME_DIR/fd_$m/views/." "$OUT/fd_$m/views/"
  fi
  python -u "$ROOT/run_experiment.py" --toys4k "$ROOT/data/toys4k_eval.csv" "${SEL[@]}" --model "$m" --save-views \
    --views-cams "$GT_DIR/gt_cams.json" --tag "fd_$m"; echo "RUN $m exit=$?"
  FAKE+=("$m=$OUT/fd_$m")
done
python -u "$ROOT/fd_eval.py" --real "$GT_DIR/gt_views" --fake "${FAKE[@]}" --out "$OUT/fd.json" \
  --captions "$ROOT/data/toys4k_eval.csv" --clip-model "$TRELLIS_TEXT_COND_MODEL" --boot "${BOOT:-200}"; echo "FD_EVAL exit=$?"
cp "$GT_DIR/summary.json" "$OUT/gt_summary.json" 2>/dev/null
