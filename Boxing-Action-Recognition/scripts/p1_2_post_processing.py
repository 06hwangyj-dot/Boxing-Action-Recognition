"""
Step 1-2. Post-process every keypoint file.

    python scripts/p1_2_post_processing.py --method sg_height

method:
    none       raw keypoints (baseline)
    height     height adjustment only
    savgol     Savitzky-Golay smoothing only (window 5, order 2)
    sg_height  SG smoothing -> height adjustment (Assignment 3 final)

Output: data/processed/<method>/<train|test>/<class>/<video>.npz
        (segments with their original frame indices)
        data/processed/<method>/quality.csv  (frames, missing, segments per video)

--view <npz path> plays the processed motion in Viser (needs utils/viser_test.py).
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, TRAIN_KEYPOINT_DIR, TEST_KEYPOINT_DIR, PROCESSED_DIR,
                    POSTPROCESS_METHODS, FPS, load_keypoints, postprocess)


def process_split(split, src_root, out_root, method):
    rows = []
    if not src_root.is_dir():
        return rows

    for path in sorted(src_root.rglob("*.npz")):
        cls = path.parent.name
        try:
            segments = load_keypoints(path)
        except (ValueError, OSError, KeyError) as e:
            print(f"  skipped {path.name}: {e}")
            continue

        arrays = {}
        n_frames = 0
        for k, (frames, seq) in enumerate(segments):
            arrays[f"frames_{k}"] = frames
            arrays[f"seq_{k}"] = postprocess(seq, method)
            n_frames += len(frames)

        out_path = out_root / split / cls / path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, n_segments=len(segments), **arrays)

        span = segments[-1][0][-1] - segments[0][0][0] + 1
        rows.append({
            "split": split, "class": cls, "video": path.stem,
            "frames_used": n_frames, "frame_span": int(span),
            "dropped_frames": int(span - n_frames), "segments": len(segments),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="none", choices=POSTPROCESS_METHODS)
    parser.add_argument("--view", default=None,
                        help="processed .npz to play in Viser after processing")
    args = parser.parse_args()

    out_root = PROCESSED_DIR / args.method
    rows = process_split("train", TRAIN_KEYPOINT_DIR, out_root, args.method)
    rows += process_split("test", TEST_KEYPOINT_DIR, out_root, args.method)

    if not rows:
        print("No keypoint files found. Run p1 first.")
        return

    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "quality.csv", index=False, encoding="utf-8")

    print(f"\nMethod: {args.method}  ->  {out_root}")
    print(df.groupby(["split", "class"]).agg(
        videos=("video", "count"),
        frames=("frames_used", "sum"),
        dropped=("dropped_frames", "sum"),
    ).to_string())

    if args.view:
        sys.path.insert(0, str(ROOT))
        from utils.viser_test import PoseViser
        with np.load(args.view) as f:
            motion = f["seq_0"]
        PoseViser(fps=FPS).play_sequence(motion)


if __name__ == "__main__":
    main()
