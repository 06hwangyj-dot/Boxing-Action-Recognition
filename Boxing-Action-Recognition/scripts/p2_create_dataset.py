"""
Step 2. Build train / val / test windows.

    python scripts/p2_create_dataset.py --method sg_height

- Train / val: clips in data/raw_keypoints/<class>/ are split BY SOURCE VIDEO
  (never by window). All clips cut from one YouTube video stay on the same side.
  The split is stratified by subtype (jab, uppercut, ...) so that every
  sub-action appears in validation when it has 2 or more videos.
- Test: clips in data/test_keypoints/<class>/. Never used for training or
  validation. p2 STOPS with an error if a test video or a test person/channel
  also appears in train/val (independence check).

Output: data/dataset/<method>/
    X_{train,val,test}.npy     (N, 30, 99)
    y_{train,val,test}.npy     (N,)
    meta_{train,val,test}.csv  class / subtype / video / person / start frame of each window
    labels.json, split.json, summary.csv, independence.csv
"""

import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PROCESSED_DIR, DATASET_DIR, POSTPROCESS_METHODS,
                    SEQ_LENGTH, STRIDE, create_windows, clip_info)

VAL_RATIO = 0.2
SPLIT_SEED = 42   # fixed so every experiment uses the same video split


def video_windows(path):
    """All windows of one processed clip (windows never cross segments)."""
    X, starts = [], []
    with np.load(path) as f:
        for k in range(int(f["n_segments"])):
            seq, frames = f[f"seq_{k}"], f[f"frames_{k}"]
            w, s = create_windows(seq)
            if len(w):
                X.append(w)
                starts.extend(frames[s].tolist())
    if not X:
        return None, []
    return np.concatenate(X), starts


def list_clips(root):
    """[{path, class, subtype, video_id, person}] for every .npz under root/<class>/"""
    clips = []
    if not root.is_dir():
        return clips
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.glob("*.npz")):
            clips.append({"path": path, "class": class_dir.name, **clip_info(path)})
    return clips


def split_by_video(clips, rng):
    """
    Assign whole source videos to val so that each (class, subtype) group
    with >= 2 videos gets about VAL_RATIO of its videos in val and keeps
    at least one video in train.
    """
    group_videos = defaultdict(set)      # (class, subtype) -> {video_id}
    video_groups = defaultdict(set)      # video_id -> {(class, subtype)}
    for c in clips:
        g = (c["class"], c["subtype"])
        group_videos[g].add(c["video_id"])
        video_groups[c["video_id"]].add(g)

    val = set()
    for g in sorted(group_videos):
        vids = sorted(group_videos[g])
        if len(vids) < 2:
            print(f"  WARNING: {g[0]}/{g[1]} has only {len(vids)} video -> train only")
            continue
        target = min(max(1, round(len(vids) * VAL_RATIO)), len(vids) - 1)
        candidates = list(vids)
        rng.shuffle(candidates)
        for v in candidates:
            if len(group_videos[g] & val) >= target:
                break
            if v in val:
                continue
            # moving v to val must leave every group of v with >= 1 train video
            if all(len(group_videos[h] - val - {v}) >= 1 for h in video_groups[v]):
                val.add(v)

    train_clips = [c for c in clips if c["video_id"] not in val]
    val_clips = [c for c in clips if c["video_id"] in val]
    return train_clips, val_clips


def check_independence(trainval, test):
    tv_videos = {c["video_id"] for c in trainval}
    tv_persons = {c["person"] for c in trainval if c["person"]}
    shared_videos = sorted({c["video_id"] for c in test} & tv_videos)
    shared_persons = sorted({c["person"] for c in test if c["person"]} & tv_persons)
    if shared_videos:
        raise ValueError(f"Test videos also used in train/val: {shared_videos}")
    if shared_persons:
        raise ValueError(f"Test persons/channels also in train/val: {shared_persons}. "
                         "Pick test videos of other people/channels.")
    if any(not c["person"] for c in trainval + test):
        print("  WARNING: some clips have no 'person' (data/sources.csv missing?) "
              "-> person independence could not be fully checked")


def collect(clips, labels):
    X, y, meta = [], [], []
    for c in clips:
        w, starts = video_windows(c["path"])
        if w is None:
            print(f"  too short (<{SEQ_LENGTH} frames), skipped: {c['class']}/{c['path'].name}")
            continue
        X.append(w)
        y.extend([labels[c["class"]]] * len(w))
        meta.extend({"class": c["class"], "subtype": c["subtype"], "video": c["path"].stem,
                     "video_id": c["video_id"], "person": c["person"], "start_frame": s}
                    for s in starts)
    if not X:
        return np.zeros((0, SEQ_LENGTH, 99), np.float32), np.zeros(0, np.int64), pd.DataFrame()
    return (np.concatenate(X).astype(np.float32),
            np.asarray(y, dtype=np.int64),
            pd.DataFrame(meta))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="none", choices=POSTPROCESS_METHODS)
    args = parser.parse_args()

    src = PROCESSED_DIR / args.method
    out = DATASET_DIR / args.method
    out.mkdir(parents=True, exist_ok=True)

    if not (src / "train").is_dir():
        raise RuntimeError(f"{src / 'train'} not found. Run p1_2 with --method {args.method} first.")

    trainval = list_clips(src / "train")
    test = list_clips(src / "test")
    labels = {cls: i for i, cls in enumerate(sorted({c["class"] for c in trainval}))}

    unknown = {c["class"] for c in test} - set(labels)
    if unknown:
        raise ValueError(f"Test classes not in training classes: {unknown}")
    check_independence(trainval, test)

    rng = np.random.default_rng(SPLIT_SEED)
    train, val = split_by_video(trainval, rng)
    missing = sorted(set(labels) - {c["class"] for c in val})
    if missing:
        raise ValueError(f"No validation video for class {missing}. Each sub-action needs "
                         "at least 2 different trainval videos (3 recommended).")
    splits = {"train": train, "val": val, "test": test}

    summary = []
    for split, clips in splits.items():
        X, y, meta = collect(clips, labels)
        np.save(out / f"X_{split}.npy", X)
        np.save(out / f"y_{split}.npy", y)
        meta.to_csv(out / f"meta_{split}.csv", index=False, encoding="utf-8")
        for c in clips:
            n = int((meta["video"] == c["path"].stem).sum()) if len(meta) else 0
            summary.append({"split": split, "class": c["class"], "subtype": c["subtype"],
                            "video_id": c["video_id"], "person": c["person"], "windows": n})

    df = pd.DataFrame(summary)
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(out / "split.json", "w", encoding="utf-8") as f:
        json.dump({s: sorted(c["path"].stem for c in clips) for s, clips in splits.items()},
                  f, indent=2, ensure_ascii=False)

    table = df.groupby(["class", "subtype", "split"]).agg(
        videos=("video_id", "nunique"), windows=("windows", "sum")).unstack("split", fill_value=0)
    table.to_csv(out / "summary.csv", encoding="utf-8")

    # who appears in which split (report: test independence)
    indep = df.groupby("split").agg(
        videos=("video_id", "nunique"),
        persons=("person", lambda s: ", ".join(sorted(set(s) - {""}))))
    indep.to_csv(out / "independence.csv", encoding="utf-8")

    print(f"\nDataset ({args.method}) -> {out}")
    print(f"window = {SEQ_LENGTH} frames, stride = {STRIDE}, labels = {labels}\n")
    print(table.to_string())
    print("\n" + indep.to_string())
    if not test:
        print("\nWARNING: no test videos found in data/test_keypoints/<class>/")


if __name__ == "__main__":
    main()
