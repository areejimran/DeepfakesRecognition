"""Merge the per-split embedding folders written by run_embed.sh into one embeddings.npz
(plus embeddings_meta.csv). Every frame keeps its original split, video ID, frame index
and label.

Usage:
    python merge_splits.py --results ~/results --dataset hidf --splits test val train
    # -> ~/results/hidf_all/embeddings.npz, embeddings_meta.csv
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="~/results")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "val", "train"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = os.path.expanduser(args.results)
    parts = []
    for s in args.splits:
        f = os.path.join(base, f"{args.dataset}_{s}", "embeddings.npz")
        if not os.path.exists(f):
            print(f"skip split '{s}': {f} not found")
            continue
        parts.append(np.load(f, allow_pickle=True))
    if not parts:
        raise SystemExit("nothing to merge")

    cat = lambda k: np.concatenate([p[k] for p in parts])
    out = dict(embeddings=cat("embeddings"), valid=cat("valid"), frame_index=cat("frame_index"),
               paths=cat("paths").astype(str), video_ids=cat("video_ids").astype(str),
               labels=cat("labels").astype(str), splits=cat("splits").astype(str),
               ckpt=np.array(str(parts[0]["ckpt"])))
    out_dir = os.path.expanduser(args.out or os.path.join(base, f"{args.dataset}_all"))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "embeddings.npz"), **out)
    meta = pd.DataFrame({"row": np.arange(len(out["embeddings"])), "video_id": out["video_ids"],
                         "frame_index": out["frame_index"], "label": out["labels"],
                         "split": out["splits"], "valid": out["valid"], "path": out["paths"]})
    meta.to_csv(os.path.join(out_dir, "embeddings_meta.csv"), index=False)
    print({k: v.shape for k, v in out.items()})
    print(meta.groupby(["split", "label"]).size().to_string())
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
