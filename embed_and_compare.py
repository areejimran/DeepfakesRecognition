"""Embed saved face frames with the trained ArcFace-Xception model, save every
embedding with its metadata, and compare unique unordered frame pairs within videos.

Input CSV (one row per frame). Default column names:
    path, label, split, video_id, frame_index
The manifest's own `split` column is kept as-is; videos are never re-split.
Videos are keyed by (split, video_id); only intra_real and intra_fake are calculated.

Pair selection: for each video, 3 unique unordered pairs of distinct valid frames are
drawn at random (seed set by --seed, default 42). A frame may appear in more than one
pair. A video with fewer than 3 possible pairs contributes all of them; a video with
fewer than 2 valid frames is skipped.

Saved files (in --out):
    embeddings.npz        frame-level: embeddings, valid, paths, video_ids, frame_index,
                          labels, splits, ckpt
    embeddings_meta.csv   row, video_id, frame_index, label, split, valid, path
                          (row i = vector i of embeddings.npz)
    video_embeddings.npz  one L2-normalized mean embedding per video
    video_meta.csv        video_id, label, split, n_frames, n_valid (row i = video vector i)
    pair_distances.csv    selected frame pairs with split, video_id, both frame indices/paths, dist
    per_video_summary.csv one row per (split, video_id): mean distance per pair type
    summary_by_pair.csv   pair-level mean/std/median by (type, split)
    summary_by_video.csv  mean of per-video means by (type, split)

Pair types:
    intra_real / intra_fake   randomly selected unique, unordered pairs of distinct frames
                              inside one video (no self-pairs or reversed duplicates)
Distance: cosine distance = 1 - cosine similarity of L2-normalized embeddings.

Usage:
    python embed_and_compare.py --csv frames.csv --path-col image_path \
        --arcface-dir insightface/recognition/arcface_torch \
        --ckpt ~/runs/wf42m_xception_full/model.pt --out results/
    # embeddings only:                      add  --extract-only
    # reuse saved embeddings (no model):    add  --embeddings results/embeddings.npz
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- model
def load_model(arcface_dir, ckpt, name, device):
    import torch

    sys.path.insert(0, os.path.abspath(os.path.expanduser(arcface_dir)))
    from backbones import get_model

    net = get_model(name, fp16=False)
    sd = torch.load(os.path.expanduser(ckpt), map_location="cpu")
    net.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    return net.to(device).eval()


def embed(net, paths, batch_size, workers, device, size=112):
    """L2-normalized 512-d embeddings with flip test (original + mirrored)."""
    import cv2
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Frames(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            img = cv2.imread(paths[i], cv2.IMREAD_COLOR)
            if img is None:
                return torch.zeros(3, size, size), False
            if img.shape[:2] != (size, size):
                img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float()
            return (x / 255.0 - 0.5) / 0.5, True  # same normalization as training

    loader = DataLoader(Frames(), batch_size=batch_size, num_workers=workers)
    feats, valid = [], []
    with torch.no_grad():
        for x, ok in loader:
            x = x.to(device)
            f = net(x) + net(torch.flip(x, dims=[3]))
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
            # .copy() matters: ok.numpy() is a view of worker shared memory and would
            # keep one open file handle per batch ("Too many open files" after ~1000)
            valid.append(ok.numpy().copy())
    return np.concatenate(feats), np.concatenate(valid)


# ----------------------------------------------------------------------------- helpers
def l2(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def pick_frames(idx, n, mode, rng):
    """Select valid frame rows; n=0 uses all, otherwise n is a maximum.
    (Not used by the current random-pair selection; kept for reference.)"""
    if len(idx) < 2:
        return None
    if n <= 0 or len(idx) <= n:
        return idx
    if mode == "random":
        return np.sort(rng.choice(idx, n, replace=False))
    return idx[np.linspace(0, len(idx) - 1, n).round().astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--arcface-dir", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--network", default="xception")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-frames", type=int, default=0,
                    help="not used by the current random-pair selection (3 random pairs per video)")
    ap.add_argument("--sampling", choices=["even", "random"], default="even",
                    help="not used by the current random-pair selection")
    ap.add_argument("--split", default=None, help="only use this original split value")
    ap.add_argument("--real-label", default="real")
    ap.add_argument("--fake-label", default="fake")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for random pair selection")
    ap.add_argument("--path-col", default="path")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--video-col", default="video_id")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--frame-col", default="frame_index")
    ap.add_argument("--embeddings", default=None,
                    help="reuse saved embeddings.npz instead of running the model")
    ap.add_argument("--extract-only", action="store_true",
                    help="save frame/video embeddings and metadata, then stop")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ read manifest
    df = pd.read_csv(args.csv)
    required = [args.path_col, args.label_col, args.video_col, args.split_col]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        sys.exit(f"Manifest is missing required columns: {missing_cols}")
    if args.frame_col not in df.columns:
        sys.exit(f"Manifest is missing required frame-index column: {args.frame_col}")

    # Only rows explicitly marked saved are candidates. Failed rows are excluded
    # because they do not represent a saved frame; unreadable saved images remain.
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() == "saved"].copy()

    # Preserve the original split assignment; --split only selects an existing value.
    if args.split is not None:
        df = df[df[args.split_col].astype(str) == args.split].copy()
    if df.empty:
        sys.exit("No manifest rows remain after filtering; check --csv, --split, and status values.")

    for col in [args.path_col, args.label_col, args.video_col, args.split_col, args.frame_col]:
        if df[col].isna().any():
            bad = int(df[col].isna().sum())
            sys.exit(f"Manifest column {col!r} contains {bad} missing values; fix these before embedding.")

    # Composite identity prevents an ID reused in another split from merging videos.
    df["_video_id"] = df[args.video_col].astype(str)
    df["_split"] = df[args.split_col].astype(str)
    df["_label"] = df[args.label_col].astype(str)
    df["_frame_index"] = df[args.frame_col]
    df["_manifest_path"] = df[args.path_col].astype(str)

    # Each source frame must occur once per (split, video). Reject duplicate frame
    # indices or paths rather than silently producing repeated frame-pair distances.
    duplicate_frame = df.duplicated(["_split", "_video_id", "_frame_index"], keep=False)
    if duplicate_frame.any():
        examples = df.loc[duplicate_frame, ["_split", "_video_id", "_frame_index"]].head(8)
        sys.exit("Duplicate frame_index rows found within (split, video_id). Examples:\n" +
                 examples.to_string(index=False))
    duplicate_path = df.duplicated(["_split", "_video_id", "_manifest_path"], keep=False)
    if duplicate_path.any():
        examples = df.loc[duplicate_path, ["_split", "_video_id", "_manifest_path"]].head(8)
        sys.exit("Duplicate frame paths found within (split, video_id). Examples:\n" +
                 examples.to_string(index=False))

    # A single (split, video_id) must have exactly one label.
    label_counts = df.groupby(["_split", "_video_id"], dropna=False)["_label"].nunique()
    mixed = label_counts[label_counts > 1]
    if len(mixed):
        sys.exit("A (split, video_id) has multiple labels; examples: " + str(list(mixed.index[:8])))

    df = df.sort_values(["_split", "_video_id", "_frame_index"]).reset_index(drop=True)
    paths = [p if os.path.isabs(p) else os.path.join(args.root, p)
             for p in df["_manifest_path"]]
    df["_resolved_path"] = paths
    video_count = df.groupby(["_split", "_video_id"], sort=False).ngroups
    print(f"{len(df)} saved-frame rows, {video_count} unique (split, video_id) videos")
    print("Original split values:", sorted(df["_split"].unique().tolist()))

    # ------------------------------------------------------------------ embeddings
    if args.embeddings:
        saved = np.load(args.embeddings, allow_pickle=True)
        saved_paths = saved["paths"].astype(str).tolist()
        if len(saved_paths) != len(set(saved_paths)):
            sys.exit("Saved embeddings file contains duplicate paths; refusing ambiguous reuse.")
        lookup = {p: i for i, p in enumerate(saved_paths)}
        missing = [p for p in paths if p not in lookup]
        if missing:
            sys.exit(f"{len(missing)} manifest frames are missing from {args.embeddings}; e.g. {missing[0]}")
        rows = np.array([lookup[p] for p in paths], dtype=int)
        emb, ok = saved["embeddings"][rows], saved["valid"][rows].astype(bool)
        # If source metadata exists in the NPZ, verify that the path maps to the
        # same identity and labels, not merely to a coincidentally matching path.
        checks = [("video_ids", df["_video_id"].to_numpy(dtype=str)),
                  ("frame_index", df["_frame_index"].to_numpy()),
                  ("labels", df["_label"].to_numpy(dtype=str)),
                  ("splits", df["_split"].to_numpy(dtype=str))]
        for key, expected in checks:
            if key in saved.files and not np.array_equal(saved[key][rows].astype(str), expected.astype(str)):
                sys.exit(f"Saved embedding metadata mismatch for {key}; do not reuse this file for this manifest.")
        print(f"reused {len(paths)} saved frame embeddings from {args.embeddings}")
    else:
        if not (args.arcface_dir and args.ckpt):
            sys.exit("--arcface-dir and --ckpt are required unless --embeddings is given")
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = load_model(args.arcface_dir, args.ckpt, args.network, device)
        emb, ok = embed(net, paths, args.batch_size, args.workers, device)
        print(f"embedded {int(ok.sum())} frames ({int((~ok).sum())} unreadable)")

    if len(emb) != len(df) or len(ok) != len(df):
        sys.exit(f"Embedding/manifest row mismatch: {len(emb)} embeddings, {len(df)} manifest rows")

    # One metadata row is retained for every saved manifest frame, including
    # unreadable images (valid=False). Metadata row i maps to vector i.
    meta = pd.DataFrame({
        "row": np.arange(len(df)),
        "video_id": df["_video_id"].to_numpy(),
        "frame_index": df["_frame_index"].to_numpy(),
        "label": df["_label"].to_numpy(),
        "split": df["_split"].to_numpy(),
        "valid": ok.astype(bool),
        "path": paths,
    })

    if not args.embeddings:
        np.savez_compressed(
            os.path.join(args.out, "embeddings.npz"),
            embeddings=emb, valid=ok.astype(bool), paths=np.asarray(paths, dtype=str),
            video_ids=meta["video_id"].to_numpy(dtype=str),
            frame_index=meta["frame_index"].to_numpy(),
            labels=meta["label"].to_numpy(dtype=str),
            splits=meta["split"].to_numpy(dtype=str),
            ckpt=np.asarray(os.path.expanduser(args.ckpt or "")),
        )
        meta.to_csv(os.path.join(args.out, "embeddings_meta.csv"), index=False)
        print("saved embeddings.npz and embeddings_meta.csv; row i maps to embedding vector i")
    else:
        # Reuse mode still writes the manifest-aligned metadata table for this run.
        meta.to_csv(os.path.join(args.out, "embeddings_meta.csv"), index=False)

    # ------------------------------------------------------------------ per-video mean embeddings
    vrows, vvecs = [], []
    for (split, vid), g in meta.groupby(["split", "video_id"], sort=False):
        g_ok = g[g["valid"]]
        vrows.append(dict(split=split, video_id=vid, label=g["label"].iloc[0],
                          n_frames=len(g), n_valid=len(g_ok)))
        if len(g_ok):
            vvecs.append(l2(emb[g_ok["row"].to_numpy()].mean(axis=0)))
    vmeta = pd.DataFrame(vrows)
    vmeta.to_csv(os.path.join(args.out, "video_meta.csv"), index=False)
    valid_video_meta = vmeta[vmeta["n_valid"] > 0].reset_index(drop=True)
    if len(vvecs):
        np.savez_compressed(
            os.path.join(args.out, "video_embeddings.npz"),
            embeddings=np.stack(vvecs),
            video_ids=valid_video_meta["video_id"].to_numpy(dtype=str),
            labels=valid_video_meta["label"].to_numpy(dtype=str),
            splits=valid_video_meta["split"].to_numpy(dtype=str),
        )
    else:
        np.savez_compressed(os.path.join(args.out, "video_embeddings.npz"),
                            embeddings=np.empty((0, emb.shape[1]), dtype=emb.dtype),
                            video_ids=np.array([], dtype=str), labels=np.array([], dtype=str),
                            splits=np.array([], dtype=str))
    print(f"saved metadata for {len(vmeta)} videos ({int((~ok).sum())} invalid frames)")
    if args.extract_only:
        return

    # Randomly select 3 unique unordered pairs per video.
    # All valid frames are eligible; frames can be reused across pairs.
    pair_rng = np.random.default_rng(args.seed)
    pairs_per_video = 3

    video_groups = {}

    for (split, vid), g in meta.groupby(["split", "video_id"], sort=False):
        idx = g.loc[g["valid"], "row"].to_numpy(dtype=int)

        if len(idx) < 2:
            print(f"skip ({split}, {vid}): fewer than 2 valid frames")
            continue

        all_pairs = list(itertools.combinations(idx.tolist(), 2))
        n_select = min(pairs_per_video, len(all_pairs))

        selected_indices = pair_rng.choice(
            len(all_pairs), size=n_select, replace=False
        )

        selected_pairs = [all_pairs[i] for i in selected_indices]

        video_groups[(split, vid)] = {
            "label": g["label"].iloc[0],
            "pairs": selected_pairs
        }

    real_count = sum(v["label"] == args.real_label for v in video_groups.values())
    fake_count = sum(v["label"] == args.fake_label for v in video_groups.values())

    print(f"{real_count} real videos, {fake_count} fake videos usable for pair analysis")
    print(f"Randomly selected up to {pairs_per_video} pairs per video (seed={args.seed})")

    pair_rows = []

    for (split, vid), info in video_groups.items():
        label = info["label"]
        if label == args.real_label:
            pair_type = "intra_real"
        elif label == args.fake_label:
            pair_type = "intra_fake"
        else:
            continue

        for row_a, row_b in info["pairs"]:
            ma, mb = meta.iloc[row_a], meta.iloc[row_b]

            cosine_similarity = float(np.dot(emb[row_a], emb[row_b]))
            cosine_distance = 1.0 - cosine_similarity

            pair_rows.append({
                "type": pair_type,
                "split": split,
                "video_id": vid,
                "frame_index_a": ma["frame_index"],
                "frame_index_b": mb["frame_index"],
                "path_a": ma["path"],
                "path_b": mb["path"],
                "dist": cosine_distance,
            })

    pair_columns = ["type", "split", "video_id", "frame_index_a", "frame_index_b",
                    "path_a", "path_b", "dist"]
    pairs = pd.DataFrame(pair_rows, columns=pair_columns)
    pairs.to_csv(os.path.join(args.out, "pair_distances.csv"), index=False)

    if pairs.empty:
        print("No eligible within-video frame pairs were found; wrote an empty pair_distances.csv")
        return

    # Pair-level descriptive statistics (pairs are not independent videos).
    by_pair = pairs.groupby(["type", "split"])["dist"].agg(
        count="count", mean="mean", std="std", median="median")
    by_pair.to_csv(os.path.join(args.out, "summary_by_pair.csv"))

    # First average the unique pairs within each video; then average videos.
    vmeans = (pairs.groupby(["type", "split", "video_id"], as_index=False)["dist"]
              .mean().rename(columns={"dist": "mean_intra_distance"}))
    by_video = vmeans.groupby(["type", "split"])["mean_intra_distance"].agg(
        n_videos="count", mean="mean", std="std", median="median")
    by_video.to_csv(os.path.join(args.out, "summary_by_video.csv"))

    per_video = (vmeans.pivot_table(index=["split", "video_id"], columns="type",
                                    values="mean_intra_distance")
                 .reset_index()
                 .merge(vmeta, on=["split", "video_id"], how="right"))
    per_video.to_csv(os.path.join(args.out, "per_video_summary.csv"), index=False)

    # Sanity-check pair uniqueness explicitly before reporting.
    pair_key = pairs.apply(lambda r: tuple(sorted((str(r["frame_index_a"]),
                                                   str(r["frame_index_b"])))), axis=1)
    uniqueness = pd.DataFrame({"split": pairs["split"], "video_id": pairs["video_id"],
                               "pair": pair_key})
    if uniqueness.duplicated(["split", "video_id", "pair"]).any():
        sys.exit("Internal error: duplicate unordered frame pair detected")

    print("\nPair-level cosine distance (0 = identical, 2 = opposite):")
    print(by_pair.round(4).to_string())
    print("\nPer-video averages (each video counts once):")
    print(by_video.round(4).to_string())
    print(f"\nSaved {len(pairs)} unique within-video pairs; no inter-video distances or AUC calculated.")


if __name__ == "__main__":
    main()
