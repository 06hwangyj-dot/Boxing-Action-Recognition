"""
Step 1. Extract MediaPipe 3D keypoints from the videos listed in data/video_list.csv.

    python scripts/p1_create_raw_keypoints.py

data/video_list.csv  (one row = one clip that contains ONLY that action)
    source   YouTube URL, or a local file path relative to data/raw_videos/
    class    attack | defense | evasion
    subtype  jab | uppercut | high_guard | parry | ducking | pull
    split    trainval  (training + validation, split by video later in p2)
             test      (never used for training/validation)
    start    clip start, "m:ss" or seconds (empty = from the beginning)
    end      clip end,   "m:ss" or seconds (empty = to the end)
    person   performer / channel name. Test persons must not appear in trainval
             (checked in p2) so test videos are independent of training data.
    crop     (optional) keep only part of the frame when 2+ people are visible,
             fractions of width[/height]: '0.5-1' = right half, '0-0.5/0-1' = left half

Output
    data/raw_keypoints/<class>/<subtype>__<video_id>__<start>-<end>.npz   (trainval)
    data/test_keypoints/<class>/<subtype>__<video_id>__<start>-<end>.npz  (test)
    data/sources.csv   source / person / detection rate of every keypoint file

Raw videos (data/raw_videos/) are NOT uploaded to GitHub. Only .npz keypoints are.
"""

import sys
import csv
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RAW_VIDEO_DIR, TRAIN_KEYPOINT_DIR, TEST_KEYPOINT_DIR, DATA_DIR,
                    VIDEO_LIST_CSV, SOURCES_CSV, SUBTYPES, FPS, parse_time,
                    iter_frames_30fps, parse_crop, apply_crop)

SKIP_EXISTING = True


# -------------------------
# Download YouTube video
# -------------------------
def download_youtube(url, out_dir):
    from pytubefix import YouTube

    yt = YouTube(url)
    video_id = yt.video_id
    filepath = Path(out_dir) / f"{video_id}.mp4"

    if filepath.is_file():
        return filepath, video_id

    stream = (
        yt.streams.filter(progressive=True, file_extension="mp4")
        .order_by("resolution").desc().first()
    )
    if stream is None:
        stream = yt.streams.filter(file_extension="mp4").first()
    if stream is None:
        raise RuntimeError("MP4 stream not found.")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    stream.download(output_path=str(out_dir), filename=f"{video_id}.mp4")
    return filepath, video_id


# -------------------------
# Extract 3D keypoints
# -------------------------
def extract_3d_keypoints(video_path, out_path, start_sec=None, end_sec=None, crop=None):
    """
    Saves an .npz with rows (frame, landmark, x, y, z, visibility).
    'frame' is the frame index inside the trimmed clip (0 = start_sec),
    so it lines up with the video frames when the clip is replayed in p4.
    """
    import mediapipe as mp
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or FPS   # source fps (recorded in sources.csv)

    rows = []
    frame_idx = 0

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model:
            # resampled to 30 fps: one 30-frame window = 1 second for every video
            for frame_idx, frame in iter_frames_30fps(cap, start_sec, end_sec):
                if frame_idx % 150 == 0:
                    print(f"  Extracting frame {frame_idx}", flush=True)
                frame = apply_crop(frame, crop)   # keep only the target person
                res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if res.pose_world_landmarks:
                    for i, lm in enumerate(res.pose_world_landmarks.landmark):
                        rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
            frame_idx += 1   # number of frames read
    finally:
        cap.release()

    if not rows:
        raise RuntimeError("No pose landmarks detected.")

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=df.to_numpy())

    detected = df["frame"].nunique()
    print(f"  saved {Path(out_path).name}: {detected}/{frame_idx} frames detected "
          f"({100 * detected / max(frame_idx, 1):.1f}%), fps={fps:.1f}", flush=True)
    return frame_idx, detected, fps


# -------------------------
# Sources log
# -------------------------
SOURCE_FIELDS = ["keypoint_file", "class", "subtype", "split", "person", "video_id",
                 "source", "local_video", "start_sec", "end_sec", "crop", "fps",
                 "total_frames", "detected_frames", "detect_rate"]


def load_sources():
    if not SOURCES_CSV.is_file():
        return {}
    with open(SOURCES_CSV, encoding="utf-8") as f:
        return {row["keypoint_file"]: row for row in csv.DictReader(f)}


def save_sources(sources):
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SOURCES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_FIELDS)
        writer.writeheader()
        for key in sorted(sources):
            writer.writerow({k: sources[key].get(k, "") for k in SOURCE_FIELDS})


def fmt(t):
    return "all" if t is None else f"{t:g}"


# -------------------------
# Main
# -------------------------
def main():
    if not VIDEO_LIST_CSV.is_file():
        print(f"{VIDEO_LIST_CSV} not found. Copy data/video_list_template.csv and fill it in.")
        return 1

    jobs = pd.read_csv(VIDEO_LIST_CSV, dtype=str, comment="#").fillna("")
    jobs.columns = [c.strip() for c in jobs.columns]
    sources = load_sources()
    print(f"{len(jobs)} clips to process", flush=True)
    ok = 0

    for i, job in jobs.iterrows():
        src = job["source"].strip()
        cls = job["class"].strip()
        subtype = job["subtype"].strip()
        split = job["split"].strip()
        person = job["person"].strip()
        start, end = parse_time(job["start"]), parse_time(job["end"])
        crop_text = job.get("crop", "").strip()

        try:
            if cls not in SUBTYPES or subtype not in SUBTYPES[cls]:
                raise ValueError(f"unknown class/subtype: {cls}/{subtype}")
            if split not in ("trainval", "test"):
                raise ValueError(f"split must be trainval or test, got '{split}'")
            if not person or "?" in person:
                raise ValueError("person (performer / channel) is not filled in")
            if "?" in crop_text:
                raise ValueError("crop is not filled in (e.g. 0.5-1 = right half)")
            crop = parse_crop(crop_text)

            if src.startswith("http"):
                video_path, vid = download_youtube(src, RAW_VIDEO_DIR / "youtube")
            else:
                video_path = RAW_VIDEO_DIR / src
                vid = Path(src).stem.replace("__", "_")
            if not Path(video_path).is_file():
                raise FileNotFoundError(video_path)

            out_root = TEST_KEYPOINT_DIR if split == "test" else TRAIN_KEYPOINT_DIR
            out_path = out_root / cls / f"{subtype}__{vid}__{fmt(start)}-{fmt(end)}.npz"
            rel = out_path.relative_to(DATA_DIR).as_posix()
            print(f"\n[{i + 2}] {split} | {cls}/{subtype} | {person} | {vid} {fmt(start)}-{fmt(end)}",
                  flush=True)

            if SKIP_EXISTING and out_path.is_file() and rel in sources:
                print("  already extracted, skipped")
                ok += 1
                continue

            total, detected, fps = extract_3d_keypoints(video_path, out_path, start, end, crop)
            sources[rel] = {
                "keypoint_file": rel, "class": cls, "subtype": subtype, "split": split,
                "person": person, "video_id": vid, "source": src,
                "local_video": Path(video_path).relative_to(RAW_VIDEO_DIR).as_posix(),
                "start_sec": "" if start is None else start,
                "end_sec": "" if end is None else end,
                "crop": crop_text,
                "fps": round(fps, 2), "total_frames": total, "detected_frames": detected,
                "detect_rate": round(detected / max(total, 1), 3),
            }
            save_sources(sources)
            ok += 1

        except Exception as e:
            print(f"  ERROR (row {i + 2}): {e}", flush=True)
            traceback.print_exc()

    print(f"\nFinished: {ok}/{len(jobs)}  (sources -> {SOURCES_CSV})")
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
