#!/bin/bash
# Embed every frame of a dataset on the CPU, one split at a time. Each finished split is
# saved on its own and skipped on re-run, so an interruption only loses the split in progress.
#
# Usage (Celeb-DF, as before):
#   setsid nohup ./run_embed.sh > embed_all.out 2>&1 < /dev/null &
# Usage (HiDF):
#   DATASET=hidf CSV=$HOME/arcface-proj/hidf_frames_saved.csv SPLITS="test val train" THREADS=8 \
#     setsid nohup ./run_embed.sh > embed_hidf.out 2>&1 < /dev/null &
#
# Env: DATASET (output prefix, default celebdf), CSV, SPLITS, CKPT, RESULTS, THREADS, ROOT
# Output: $RESULTS/<DATASET>_<split>/{embeddings.npz,embeddings_meta.csv,video_embeddings.npz,video_meta.csv}
ROOT="${ROOT:-$HOME/arcface-proj}"
DATASET="${DATASET:-celebdf}"
CSV="${CSV:-$ROOT/frames_saved.csv}"
SPLITS="${SPLITS:-test val train}"
CKPT="${CKPT:-$HOME/runs/wf42m_xception_full/model.pt}"
RESULTS="${RESULTS:-$HOME/results}"
THREADS="${THREADS:-16}"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

cd "$ROOT"
source venv/bin/activate
ulimit -n 4096
for S in $SPLITS; do
  if [ -f "$RESULTS/${DATASET}_$S/embeddings.npz" ]; then
    echo "$S already done, skipping"; continue
  fi
  echo "=== $DATASET $S start $(date) ==="
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$THREADS" python "$HERE/embed_and_compare.py" \
      --csv "$CSV" --path-col image_path --split "$S" \
      --arcface-dir insightface/recognition/arcface_torch \
      --ckpt "$CKPT" \
      --batch-size 32 --workers 4 --extract-only --out "$RESULTS/${DATASET}_$S"
  echo "=== $DATASET $S end $(date) ==="
done
echo "ALL DONE $(date)"
