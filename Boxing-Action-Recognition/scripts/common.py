"""
Shared settings and helpers used by every pipeline step (p1_2 ~ p4).

Keeping one copy of the loader / post-processing / windowing code here
guarantees that training (p2, p3) and prediction (p4) see the input in
exactly the same way.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ==========================================
# 1. Paths
# ==========================================
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"          # NOT uploaded to GitHub
TRAIN_KEYPOINT_DIR = DATA_DIR / "raw_keypoints"  # train + val videos, one folder per class
TEST_KEYPOINT_DIR = DATA_DIR / "test_keypoints"  # self-filmed test videos, one folder per class
PROCESSED_DIR = DATA_DIR / "processed"           # rebuilt by p1_2
DATASET_DIR = DATA_DIR / "dataset"               # rebuilt by p2
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
VIDEO_LIST_CSV = DATA_DIR / "video_list.csv"     # input list for p1 (sources, trim times)
SOURCES_CSV = DATA_DIR / "sources.csv"           # written by p1 (one row per keypoint file)

# 3 classes, each made of 2 sub-actions (subtype is kept for analysis only;
# the model is trained on the 3 classes)
SUBTYPES = {
    "attack": ["jab", "uppercut"],
    "defense": ["high_guard", "parry"],
    "evasion": ["ducking", "pull"],
}


# ==========================================
# 2. Settings
# ==========================================
FPS = 30
SEQ_LENGTH = 30          # frames per window (1 second)
STRIDE = 15              # window step
N_LANDMARKS = 33

# Missing-frame handling: gaps of up to MAX_GAP frames are linearly
# interpolated; longer gaps split the video into separate segments so
# that no window crosses a large hole.
MAX_GAP = 5

# BlazePose landmark ids
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_FOOT, RIGHT_FOOT = 31, 32

# Savitzky-Golay setting chosen in Assignment 3 (window 5, order 2)
SG_WINDOW = 5
SG_POLYORDER = 2

POSTPROCESS_METHODS = ["none", "height", "savgol", "sg_height"]


# ==========================================
# 3. Read video frames at a fixed 30 fps
# ==========================================
def iter_frames_30fps(cap, start_sec=None, end_sec=None):
    """
    Yield (t, frame) where frame t is the source frame shown at
    start_sec + t / FPS. Videos filmed at 60 fps (most YouTube Shorts)
    or 24/25 fps are resampled to 30 fps, so one 30-frame window is
    always 1 second of motion.
    """
    import cv2
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    start = start_sec or 0.0
    first = int(round(start * src_fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    src_idx, frame = first - 1, None
    t = 0
    while True:
        time_sec = start + t / FPS
        if end_sec is not None and time_sec >= end_sec:
            break
        want = int(round(time_sec * src_fps))
        while src_idx < want:
            ok, frame = cap.read()
            if not ok:
                return
            src_idx += 1
        yield t, frame
        t += 1


# ==========================================
# 4. Load keypoints (.npz from p1)
# ==========================================
def load_keypoints(npz_path, max_gap=MAX_GAP):
    """
    Load MediaPipe world landmarks saved by p1.

    Returns a list of segments. Each segment is an array (T, 33, 3) of
    consecutive frames. Frames where no person was detected are filled
    by linear interpolation when the gap is short (<= max_gap); longer
    gaps cut the video into separate segments.
    """
    with np.load(npz_path, allow_pickle=True) as f:
        data = f["data"]

    if data.size == 0:
        raise ValueError("Empty keypoint data.")

    df = pd.DataFrame(
        data, columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )
    df["frame"] = df["frame"].astype(int)
    df["landmark"] = df["landmark"].astype(int)

    frames, poses = [], []
    for frame_id, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        if not np.array_equal(group["landmark"].values, np.arange(N_LANDMARKS)):
            continue
        pts = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if not np.isfinite(pts).all():
            continue
        frames.append(frame_id)
        poses.append(pts)

    if not poses:
        raise ValueError("No valid pose frames.")

    frames = np.asarray(frames)
    poses = np.asarray(poses, dtype=np.float32)

    segments = []
    seg_frames, seg_poses = [frames[0]], [poses[0]]

    for prev_f, f, prev_p, p in zip(frames[:-1], frames[1:], poses[:-1], poses[1:]):
        gap = f - prev_f - 1
        if gap == 0:
            pass
        elif gap <= max_gap:
            # linear interpolation for the missing frames
            for k in range(1, gap + 1):
                alpha = k / (gap + 1)
                seg_frames.append(prev_f + k)
                seg_poses.append((1 - alpha) * prev_p + alpha * p)
        else:
            segments.append((np.asarray(seg_frames), np.asarray(seg_poses, dtype=np.float32)))
            seg_frames, seg_poses = [], []
        seg_frames.append(f)
        seg_poses.append(p)

    segments.append((np.asarray(seg_frames), np.asarray(seg_poses, dtype=np.float32)))
    return segments


# ==========================================
# 5. Post-processing (from Assignment 3)
# ==========================================
def height_adjust(seq):
    """Lower foot of each frame is moved to y = 0 (ground)."""
    seq = seq.copy()
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    return seq


def savgol(seq, window=SG_WINDOW, polyorder=SG_POLYORDER):
    """Savitzky-Golay smoothing along time (axis 0)."""
    if len(seq) < window:
        return seq.copy()
    out = savgol_filter(seq, window_length=window, polyorder=polyorder,
                        axis=0, mode="interp")
    return out.astype(np.float32)


def postprocess(seq, method):
    if method == "none":
        return seq.copy()
    if method == "height":
        return height_adjust(seq)
    if method == "savgol":
        return savgol(seq)
    if method == "sg_height":
        # smoothing first, so that foot jitter does not shake the whole body
        return height_adjust(savgol(seq))
    raise ValueError(f"Unknown post-processing method: {method}")


# ==========================================
# 6. Windowing
# ==========================================
def create_windows(seq, seq_length=SEQ_LENGTH, stride=STRIDE):
    """
    seq: (T, 33, 3)
    return: windows (N, seq_length, 99), start indices (N,)
    """
    windows, starts = [], []
    for start in range(0, len(seq) - seq_length + 1, stride):
        windows.append(seq[start:start + seq_length].reshape(seq_length, -1))
        starts.append(start)
    if not windows:
        return np.zeros((0, seq_length, N_LANDMARKS * 3), np.float32), np.zeros(0, int)
    return np.asarray(windows, dtype=np.float32), np.asarray(starts)


# ==========================================
# 7. Clip info (subtype / video / person of each keypoint file)
# ==========================================
def parse_time(value):
    """'1:05' -> 65.0, '65' -> 65.0, '' -> None"""
    value = str(value).strip()
    if not value:
        return None
    sec = 0.0
    for part in value.split(":"):
        sec = sec * 60 + float(part)
    return sec


def parse_crop(value):
    """
    Crop region as fractions of the frame, used when 2+ people are in the video
    (MediaPipe tracks only one person).
        '0.5-1'          horizontal only (right half)
        '0.5-1/0-0.8'    horizontal / vertical
        ''               no crop
    returns (left, right, top, bottom) or None
    """
    value = str(value).strip()
    if not value:
        return None
    parts = value.split("/")
    l, r = (float(v) for v in parts[0].split("-"))
    t, b = (float(v) for v in parts[1].split("-")) if len(parts) > 1 else (0.0, 1.0)
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError(f"crop must be fractions 0~1 like '0.5-1', got '{value}'")
    return l, r, t, b


def apply_crop(frame, crop):
    if crop is None:
        return frame
    h, w = frame.shape[:2]
    l, r, t, b = crop
    return frame[int(t * h):int(b * h), int(l * w):int(r * w)]


def clip_info(npz_path):
    """
    Info for one keypoint file: subtype, video_id, person.
    Read from data/sources.csv (written by p1); if missing, parsed from the
    file name '<subtype>__<video_id>__<start>-<end>.npz'.
    """
    npz_path = Path(npz_path)
    parts = npz_path.stem.split("__")
    info = {
        "subtype": parts[0] if len(parts) >= 2 else "",
        "video_id": parts[1] if len(parts) >= 2 else npz_path.stem,
        "person": "",
    }
    if SOURCES_CSV.is_file():
        df = _sources()
        key = f"/{npz_path.parent.name}/{npz_path.name}"   # /<class>/<file>.npz
        row = df[df["keypoint_file"].str.endswith(key)]
        if len(row):
            r = row.iloc[0]
            info.update(subtype=r["subtype"], video_id=r["video_id"], person=r["person"])
    return info


_SOURCES_CACHE = None


def _sources():
    global _SOURCES_CACHE
    if _SOURCES_CACHE is None:
        _SOURCES_CACHE = pd.read_csv(SOURCES_CSV, dtype=str).fillna("")
    return _SOURCES_CACHE


# ==========================================
# 8. Labels
# ==========================================
def load_labels(dataset_dir):
    with open(Path(dataset_dir) / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [name for name, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    return labels, class_names
