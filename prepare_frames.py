"""Inspect a frames manifest and write a clean frame-level CSV for embed_and_compare.py.

Reads <dataset>/faces_fixed5/frames_manifest_carina.csv (read-only), prints what is in it
(columns, label and split values, frames per video, whether the image files exist), keeps
the rows whose status is "saved", and makes sure an `image_path` column exists. The
manifest's own split / label / video_id / frame_index columns are kept untouched.

Usage:
    python prepare_frames.py \
        --manifest /mnt/data2/kbasscomp290/datasets/HiDF/faces_fixed5/frames_manifest_carina.csv \
        --out ~/arcface-proj/hidf_frames_saved.csv
"""
import argparse
import os
import sys

import pandas as pd


SKIP = {"frame_index", "sample_number", "x", "y", "width", "height", "face_confidence",
        "output_path", "image_path", "image_relative_path", "status"}


def diagnose(df):
    """Show what could identify a video when the manifest has no video_id column."""
    print("\nfirst row:")
    print(df.iloc[0].to_string())
    for c in ("split", "label"):
        if c in df.columns:
            print(f"\n{c} values:", df[c].astype(str).value_counts().to_dict())
    print("\ncandidate columns for a video ID (distinct values; frames per value):")
    for c in df.columns:
        if c in SKIP:
            continue
        n = df[c].nunique()
        if 1 < n < len(df):
            sizes = df.groupby(c).size()
            print(f"  {c}: {n} distinct; frames per value min {sizes.min()}, "
                  f"max {sizes.max()}, most common {sizes.mode().iloc[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path-col", default=None, help="image path column (auto: image_path, else output_path)")
    ap.add_argument("--ref-by", default=None,
                    help="column shared by a fake video and its real video (e.g. pair_id); adds a "
                         "ref_video_id column = the real video of the same pair, for fake videos")
    ap.add_argument("--real-label", default="real")
    ap.add_argument("--fake-label", default="fake")
    ap.add_argument("--video-from", default=None,
                    help="build video_id by joining these manifest columns (comma-separated, "
                         "e.g. path) when the manifest has no video_id column")
    args = ap.parse_args()

    df = pd.read_csv(os.path.expanduser(args.manifest))
    print(f"{len(df)} rows; columns: {list(df.columns)}")

    col = args.path_col or next((c for c in ("image_path", "output_path") if c in df.columns), None)
    if col is None:
        sys.exit("no image path column found (looked for image_path, output_path); use --path-col")
    if "video_id" not in df.columns:
        if not args.video_from:
            print("\nThe manifest has no video_id column.")
            diagnose(df)
            sys.exit("\nPick the column(s) that identify one video (about 5 frames each) and rerun "
                     "with --video-from <col>[,<col2>]")
        cols = [c.strip() for c in args.video_from.split(",")]
        bad = [c for c in cols if c not in df.columns]
        if bad:
            sys.exit(f"--video-from: no such column(s) {bad}")
        df["video_id"] = df[cols].astype(str).agg("__".join, axis=1)
        print("built video_id from", cols)
    missing = [c for c in ("split", "label", "video_id") if c not in df.columns]
    if missing:
        sys.exit(f"manifest has no column(s): {missing}")
    print("image path column:", col)
    if "frame_index" not in df.columns:
        print("WARNING: no frame_index column; frames will be ordered by path and frame_index saved as -1")

    if "status" in df.columns:
        print("\nrows by split / label / status:")
        print(df.groupby(["split", "label", "status"]).size().to_string())
        ok = df[df["status"] == "saved"].copy()
    else:
        print("\n(no status column; keeping all rows)")
        ok = df.copy()
    if col != "image_path":
        ok["image_path"] = ok[col]

    print("\nlabel values:", sorted(ok["label"].astype(str).unique()))
    print("split values:", sorted(ok["split"].astype(str).unique()))

    per = ok.groupby("video_id").size()
    print(f"\nvideos: {len(per)}   frames kept: {len(ok)}")
    print("frames per video (frames: number of videos):")
    print(per.value_counts().sort_index().to_string())
    multi = ok.groupby("video_id")[["split", "label"]].nunique()
    bad = multi[(multi["split"] > 1) | (multi["label"] > 1)]
    print("videos with more than one split or label:", len(bad))

    sample = ok.sample(min(200, len(ok)), random_state=0)["image_path"]
    exists = sum(os.path.exists(p) for p in sample)
    print(f"image files found on disk (sample of {len(sample)}): {exists}")
    try:
        import cv2

        for p in sample[:3]:
            im = cv2.imread(p)
            print("example frame shape:", None if im is None else im.shape, os.path.basename(p))
    except ImportError:
        pass

    if args.ref_by:
        if args.ref_by not in ok.columns:
            sys.exit(f"--ref-by: no such column {args.ref_by}")
        vids = ok.drop_duplicates("video_id")[["video_id", "label", "split", args.ref_by]]
        vids = vids.assign(label=vids["label"].astype(str))
        real_by = vids[vids["label"] == args.real_label].groupby(args.ref_by)["video_id"].apply(list)
        fakes = vids[vids["label"] == args.fake_label]
        ref = {}
        for _, r in fakes.iterrows():
            cands = real_by.get(r[args.ref_by], [])
            if len(cands) == 1:
                ref[r["video_id"]] = cands[0]
        ok["ref_video_id"] = ok["video_id"].map(ref).fillna("")
        split_of = dict(zip(vids["video_id"], vids["split"].astype(str)))
        cross = sum(split_of[f] != split_of[rv] for f, rv in ref.items())
        n_real_per = real_by.apply(len)
        print(f"\nfake->real link by '{args.ref_by}': {len(fakes)} fake videos, {len(ref)} matched to exactly "
              f"one real video, {len(fakes) - len(ref)} unmatched")
        print(f"  groups with {args.ref_by} holding 0/1/2+ real videos: "
              f"{int((vids.groupby(args.ref_by)['label'].apply(lambda x: (x == args.real_label).sum()) == 0).sum())}/"
              f"{int((n_real_per == 1).sum())}/{int((n_real_per > 1).sum())}")
        print(f"  matched pairs whose real and fake videos are in different splits: {cross}")
        ex = list(ref.items())[:3]
        for f, rv in ex:
            print("  example:", f, "->", rv)

    out = os.path.expanduser(args.out)
    ok.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(ok)} frames)")
    print("use --n-frames <= the smallest common frames-per-video count above")


if __name__ == "__main__":
    main()
