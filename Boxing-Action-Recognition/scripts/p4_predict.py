"""
Step 4. Predict unseen test videos and render a demo video.

    python scripts/p4_predict.py --exp exp0_baseline --seed 0 \
        --inputs data/test_keypoints/<class>/<video>.npz [more .npz ...]

For each input:
  - the same post-processing as the experiment (config.json) is applied
  - a 30-frame window slides with stride 15; each window gets probabilities
  - each frame shows the average probability of the windows covering it
    (segment-level display, updated every 0.5 s)

Output (results/<exp>/demo/):
  <video>_frames.csv   per-frame predicted label + probabilities
  demo.mp4             all inputs concatenated, labels drawn on the video
                       - top bar: predicted label + confidence
                       - true label (from the class folder) and red frame when wrong
                       - bottom strip: prediction timeline, white cursor = now
The original video is looked up in data/sources.csv (local_video, start_sec).
If it is not in data/raw_videos/ (e.g. someone cloned the repo),
the skeleton is drawn on a black background instead (so the demo can be
reproduced from keypoints alone).

--unity also writes Unity-compatible CSVs of the processed motion.

Continuous demo video (several actions in a row, not in video_list.csv):

    python scripts/p4_predict.py --exp exp0_baseline --seed 0 \
        --video demo/my_combo.mp4 --person "<performer/channel>" \
        --start 0:05 --end 1:50 --labels data/demo_labels.csv

  --video    local file under data/raw_videos/ or a YouTube URL
  --person   performer / channel name. Stops with an error if this person or
             the same video is already in data/sources.csv (train/val/test),
             so the demo really is an unseen input.
  --labels   (optional) true label per time range, CSV with columns
                 start,end,class          (times in the ORIGINAL video, m:ss or s)
                 0:05,0:12,attack
                 0:12,0:20,defense
             Frames outside every range have no true label (no WRONG mark).
             Without --labels only the prediction is drawn.
  Several demo clips in one MP4: --demo-list data/demo_list.csv
      source,start,end,crop,person,class
      https://youtu.be/AAA,0:30,0:54,0-0.5,ChannelA,0:30-0:38=attack;0:38-0:54=evasion
      https://youtu.be/BBB,0,0:20,0.5-1,ChannelB,defense
      https://youtu.be/CCC,0:38,2:00,,ChannelC,
  class = one class for the whole clip, or 'start-end=class;...' ranges
  (original-video time), or empty (prediction only, no true label).
  Clips are rendered in list order into one demo.mp4.

  Keypoints are extracted once (same MediaPipe settings as p1) and saved to
  data/demo_keypoints/, with one row in data/demo_sources.csv, so the demo
  can be re-rendered from keypoints alone (skeleton background) after cloning.
"""

import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, DATA_DIR, RAW_VIDEO_DIR, CHECKPOINT_DIR, RESULTS_DIR, SOURCES_CSV,
                    SEQ_LENGTH, STRIDE, FPS, load_keypoints, postprocess, create_windows,
                    iter_frames_30fps, parse_crop, apply_crop, make_features, parse_time)
from models import build_model

OUT_H = 720
DEMO_KEYPOINT_DIR = DATA_DIR / "demo_keypoints"   # continuous demo clips (not train/val/test)
DEMO_SOURCES_CSV = DATA_DIR / "demo_sources.csv"
PALETTE = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53),
           (171, 71, 188), (0, 172, 193), (255, 112, 67), (158, 157, 36)]  # RGB
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
              (23, 24), (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12)]


def bgr(i):
    r, g, b = PALETTE[i % len(PALETTE)]
    return (b, g, r)


# -------------------------
# Prediction
# -------------------------
@torch.no_grad()
def predict_video(model, npz_path, method, num_classes, device, feature="pos"):
    """Return per-frame probabilities (n_frames, C) with NaN where no window covers."""
    segments = load_keypoints(npz_path)
    last = int(segments[-1][0][-1])
    frame_probs = np.zeros((last + 1, num_classes))
    counts = np.zeros(last + 1)
    poses = {}

    for frames, seq in segments:
        seq = postprocess(seq, method)
        for f, p in zip(frames, seq):
            poses[int(f)] = p
        X, starts = create_windows(seq)
        if not len(X):
            continue
        X = make_features(X, feature)   # same input features as training
        probs = torch.softmax(model(torch.from_numpy(X).to(device)), 1).cpu().numpy()
        for s, p in zip(starts, probs):
            idx = frames[s:s + SEQ_LENGTH]
            frame_probs[idx] += p
            counts[idx] += 1

    with np.errstate(invalid="ignore"):
        frame_probs = frame_probs / counts[:, None]
    frame_probs[counts == 0] = np.nan
    return frame_probs, poses


# -------------------------
# Drawing
# -------------------------
def find_video(npz_path):
    """(video path, clip start in seconds, crop) from data/sources.csv
    (or data/demo_sources.csv), or (None, 0, None)."""
    row = []
    for csv_path in (SOURCES_CSV, DEMO_SOURCES_CSV):
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path, dtype=str).fillna("")
        row = df[df["keypoint_file"].str.endswith(f"/{npz_path.parent.name}/{npz_path.name}")]
        if len(row):
            break
    if not len(row):
        return None, 0.0, None
    r = row.iloc[0]
    path = RAW_VIDEO_DIR / r["local_video"]
    start = float(r["start_sec"]) if r["start_sec"] else 0.0
    crop = parse_crop(r.get("crop", ""))
    return (path, start, crop) if path.is_file() else (None, 0.0, None)


def draw_skeleton(pose, size):
    """World landmarks (meters, y up) projected to a black canvas."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    if pose is None:
        return img
    xy = pose[:, :2].copy()
    xy[:, 1] *= -1
    scale = h * 0.4
    pts = (xy * scale + [w / 2, h / 2]).astype(int)
    for a, b in POSE_EDGES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (220, 220, 220), 3, cv2.LINE_AA)
    for p in pts[11:]:
        cv2.circle(img, tuple(p), 4, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def draw_overlay(img, probs, true_label, class_names, timeline, t, n_frames, true_timeline=None):
    h, w = img.shape[:2]
    pad = 12
    y0 = 132
    panel_w = min(w, 510)
    panel_h = y0 + 26 * len(class_names) + 5
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.72, img, 0.28, 0)
    valid = probs is not None and np.isfinite(probs).all()
    pred = class_names[int(np.argmax(probs))] if valid else "N/A"
    conf = float(np.max(probs)) if valid else None
    if not valid:
        status, color = "NO PREDICTION", (200, 200, 200)
    elif true_label is None:
        status, color = "PREDICTION ONLY", (200, 200, 200)
    elif pred == true_label:
        status, color = "SUCCESS", (90, 220, 90)
    else:
        status, color = "FAILED", (60, 60, 255)
    cv2.putText(img, status, (pad, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    confidence = f"{conf:.0%}" if conf is not None else "N/A"
    for y, text in [(58, f"Ground Truth: {true_label or 'N/A'}"),
                    (84, f"Prediction: {pred}"), (110, f"Confidence: {confidence}")]:
        cv2.putText(img, text, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # probability bars
    bar_w = min(260, w // 3)
    for i, c in enumerate(class_names):
        p = 0.0 if probs is None or np.isnan(probs).any() else float(probs[i])
        y = y0 + 26 * i
        cv2.putText(img, c, (pad, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        x0 = pad + 150
        cv2.rectangle(img, (x0, y + 3), (x0 + bar_w, y + 18), (80, 80, 80), -1)
        cv2.rectangle(img, (x0, y + 3), (x0 + int(bar_w * p), y + 18), bgr(i), -1)
        cv2.putText(img, f"{p * 100:4.0f}%", (x0 + bar_w + 8, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # timeline strip
    strip_h = 18
    y1 = h - strip_h - 6
    for f in range(n_frames):
        x_a = int(f / n_frames * w)
        x_b = max(x_a + 1, int((f + 1) / n_frames * w))
        k = timeline[f]
        col = (60, 60, 60) if k < 0 else bgr(k)
        cv2.rectangle(img, (x_a, y1), (x_b, y1 + strip_h), col, -1)
    cx = int(t / n_frames * w)
    # true-label strip just above it (only for continuous demos with --labels)
    if true_timeline is not None:
        y2 = y1 - 10
        for f in range(n_frames):
            k = true_timeline[f]
            if k < 0:
                continue
            x_a = int(f / n_frames * w)
            x_b = max(x_a + 1, int((f + 1) / n_frames * w))
            cv2.rectangle(img, (x_a, y2), (x_b, y2 + 6), bgr(k), -1)
    cv2.line(img, (cx, y1 - 14 if true_timeline is not None else y1 - 4),
             (cx, y1 + strip_h + 4), (255, 255, 255), 2)

    return img


def render(writer, npz_path, frame_probs, poses, class_names, true_label, video_info=None):
    """true_label: one class name for the whole clip, None, or a per-frame list
    (continuous demo; entries may be None where no true label is given)."""
    n = len(frame_probs)
    timeline = [-1 if np.isnan(p).any() else int(np.argmax(p)) for p in frame_probs]
    per_frame = isinstance(true_label, (list, tuple))
    true_timeline = ([class_names.index(c) if c in class_names else -1 for c in true_label]
                     if per_frame else None)
    video, start_sec, crop = video_info if video_info else find_video(npz_path)
    cap, frames = None, None
    if video:
        cap = cv2.VideoCapture(str(video))
        frames = iter_frames_30fps(cap, start_sec)   # same 30 fps frames as p1

    for t in range(n):
        if t % 150 == 0:
            print(f"  Rendering {t}/{n} frames", flush=True)
        frame = None
        if frames is not None:
            frame = next(frames, (None, None))[1]
            if frame is not None:
                frame = apply_crop(frame, crop)   # same region the keypoints came from
        if frame is None:
            frame = draw_skeleton(poses.get(t), writer.size)
        # fit into the writer canvas (letterbox, keep aspect ratio)
        W, H = writer.size
        scale = min(H / frame.shape[0], W / frame.shape[1])
        fw, fh = int(frame.shape[1] * scale), int(frame.shape[0] * scale)
        frame = cv2.resize(frame, (fw, fh))
        canvas = np.zeros((H, W, 3), np.uint8)
        x, y = (W - fw) // 2, (H - fh) // 2
        canvas[y:y + fh, x:x + fw] = frame
        tl = true_label[t] if per_frame else true_label
        canvas = draw_overlay(canvas, frame_probs[t], tl, class_names, timeline, t, n,
                              true_timeline)
        writer.write(canvas)

    if cap is not None:
        cap.release()
    return video


# -------------------------
# Continuous demo video
# -------------------------
def check_unseen(person, video_id, source):
    """Stop if the demo person/channel or video is already used in train/val/test."""
    if not SOURCES_CSV.is_file():
        print("  WARNING: data/sources.csv not found -> unseen check skipped")
        return
    df = pd.read_csv(SOURCES_CSV, dtype=str).fillna("")
    norm = lambda s: s.strip().lower().lstrip("@")
    same_person = df[df["person"].map(norm) == norm(person)]
    same_video = df[(df["video_id"] == video_id) | (df["source"] == source)]
    problems = []
    if len(same_person):
        problems.append(f"person/channel '{person}' is used in "
                        f"{sorted(set(same_person['split']))} ({len(same_person)} clips)")
    if len(same_video):
        problems.append(f"video '{video_id}' is used in "
                        f"{sorted(set(same_video['split']))} ({len(same_video)} clips)")
    if problems:
        raise SystemExit("Demo input is NOT unseen: " + "; ".join(problems))
    print(f"  unseen check OK: '{person}' / {video_id} not in data/sources.csv "
          f"({df['person'].nunique()} persons, {df['video_id'].nunique()} videos checked)")


def prepare_demo_video(src, person, start, end, crop_text):
    """Download (if URL) + extract keypoints once. Returns (npz path, (video, start, crop))."""
    from p1_create_raw_keypoints import download_youtube, extract_3d_keypoints, fmt

    if src.startswith("http"):
        video_path, vid = download_youtube(src, RAW_VIDEO_DIR / "youtube")
    else:
        video_path = Path(src)
        if not video_path.is_absolute():
            video_path = RAW_VIDEO_DIR / src
        vid = video_path.stem.replace("__", "_")
    if not Path(video_path).is_file():
        raise FileNotFoundError(video_path)

    check_unseen(person, vid, src)
    crop = parse_crop(crop_text)
    npz = DEMO_KEYPOINT_DIR / "demo" / f"{vid}__{fmt(start)}-{fmt(end)}.npz"
    rel = npz.relative_to(DATA_DIR).as_posix()
    cached = pd.read_csv(DEMO_SOURCES_CSV, dtype=str).fillna("") if DEMO_SOURCES_CSV.is_file() else pd.DataFrame()
    matching = cached[cached["keypoint_file"] == rel] if "keypoint_file" in cached else pd.DataFrame()
    same_crop = len(matching) > 0 and parse_crop(matching.iloc[-1].get("crop", "")) == crop
    if npz.is_file() and same_crop:
        print(f"  keypoints exist, reused: {npz.relative_to(ROOT)}")
    else:
        total, detected, fps = extract_3d_keypoints(video_path, npz, start, end, crop)
        rows = pd.read_csv(DEMO_SOURCES_CSV, dtype=str).fillna("") \
            if DEMO_SOURCES_CSV.is_file() else pd.DataFrame()
        rel = npz.relative_to(DATA_DIR).as_posix()
        if len(rows):
            rows = rows[rows["keypoint_file"] != rel]
        try:
            local = Path(video_path).resolve().relative_to(RAW_VIDEO_DIR.resolve()).as_posix()
        except ValueError:
            local = str(video_path)
        row = {"keypoint_file": rel, "person": person, "video_id": vid, "source": src,
               "local_video": local, "start_sec": "" if start is None else start,
               "end_sec": "" if end is None else end, "crop": crop_text, "fps": round(fps, 2),
               "total_frames": total, "detected_frames": detected,
               "detect_rate": round(detected / max(total, 1), 3)}
        pd.concat([rows, pd.DataFrame([row])], ignore_index=True).to_csv(
            DEMO_SOURCES_CSV, index=False, encoding="utf-8")
    return npz, (Path(video_path), start or 0.0, crop)


def parse_label_spec(spec):
    """'attack' or '0:30-0:38=attack;0:38-0:54=evasion' -> DataFrame start,end,class."""
    spec = spec.strip()
    if not spec:
        return pd.DataFrame(columns=["start", "end", "class"])
    if "=" not in spec:
        return pd.DataFrame([{"start": "0", "end": "999999", "class": spec}])
    rows = []
    for part in spec.split(";"):
        if not part.strip():
            continue
        rng, cls = part.split("=")
        a, b = rng.strip().split("-")
        rows.append({"start": a, "end": b, "class": cls.strip()})
    return pd.DataFrame(rows)


def load_segment_labels(path, n_frames, clip_start, class_names):
    """CSV start,end,class (original-video time), or a DataFrame with those
    columns -> per-frame list of class names / None."""
    if isinstance(path, pd.DataFrame):
        df = path
    else:
        df = pd.read_csv(path, dtype=str, comment="#").fillna("")
        df.columns = [c.strip() for c in df.columns]
    labels = [None] * n_frames
    for _, r in df.iterrows():
        cls = r["class"].strip()
        if cls not in class_names:
            raise ValueError(f"{path}: unknown class '{cls}' (expected {class_names})")
        a = int(round((parse_time(r["start"]) - clip_start) * FPS))
        b = int(round((parse_time(r["end"]) - clip_start) * FPS))
        for t in range(max(a, 0), min(b, n_frames)):
            labels[t] = cls
    return labels


class Writer:
    def __init__(self, path, size):
        self.size = size
        self.path = path
        self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        if not self.vw.isOpened():
            raise RuntimeError(f"Cannot open video writer: {path}")

    def write(self, img):
        self.vw.write(img)

    def release(self):
        self.vw.release()


def export_unity_csv(poses, path):
    rows = [[t, j, *map(float, poses[t][j]), 1.0] for t in sorted(poses) for j in range(33)]
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]).to_csv(
        path, index=False)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inputs", nargs="+", default=[], help="test .npz files")
    parser.add_argument("--video", default=None,
                        help="continuous demo video (path under data/raw_videos/ or YouTube URL)")
    parser.add_argument("--person", default=None, help="performer / channel of --video")
    parser.add_argument("--start", default="", help="clip start of --video, m:ss or s")
    parser.add_argument("--end", default="", help="clip end of --video, m:ss or s")
    parser.add_argument("--crop", default="", help="crop of --video, e.g. 0.5-1 (see p1)")
    parser.add_argument("--labels", default=None,
                        help="CSV start,end,class: true label per time range of --video")
    parser.add_argument("--demo-list", default=None,
                        help="CSV source,start,end,crop,person,class: several demo clips")
    parser.add_argument("--out", default=None, help="output mp4 (default results/<exp>/demo/demo.mp4)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--unity", action="store_true")
    args = parser.parse_args()
    if not args.inputs and not args.video and not args.demo_list:
        parser.error("give --inputs, --video and/or --demo-list")
    if args.video and not args.person:
        parser.error("--video needs --person (performer / channel) for the unseen check")

    with open(CHECKPOINT_DIR / args.exp / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    class_names = config["class_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config["model"], len(class_names)).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / args.exp / f"seed{args.seed}.pth",
                                     map_location=device, weights_only=True))
    model.eval()

    out_dir = RESULTS_DIR / args.exp / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / "demo.mp4"
    tmp_path = out_path.with_suffix(".tmp.mp4")

    jobs = []   # (npz, video_info or None, is_continuous_demo, labels: path/DataFrame/None)
    for inp in args.inputs:
        npz = Path(inp)
        if not npz.is_absolute():
            npz = ROOT / npz
        jobs.append((npz, None, npz.parent.parent.name == DEMO_KEYPOINT_DIR.name, args.labels))
    if args.video:
        npz, info = prepare_demo_video(args.video, args.person, parse_time(args.start),
                                       parse_time(args.end), args.crop)
        jobs.append((npz, info, True, args.labels))
    if args.demo_list:
        demo = pd.read_csv(args.demo_list, dtype=str, comment="#").fillna("")
        demo.columns = [c.strip() for c in demo.columns]
        for i, r in demo.iterrows():
            print(f"\n[demo {i + 1}/{len(demo)}] {r['source']} {r['start']}-{r['end']} "
                  f"crop={r.get('crop', '') or '-'} | {r['person']}", flush=True)
            if not r["person"].strip() or "?" in r["person"]:
                raise SystemExit(f"{args.demo_list} row {i + 2}: person (channel) is not filled in")
            npz, info = prepare_demo_video(r["source"].strip(), r["person"].strip(),
                                           parse_time(r["start"]), parse_time(r["end"]),
                                           r.get("crop", "").strip())
            jobs.append((npz, info, True, parse_label_spec(r.get("class", ""))))

    writer = Writer(tmp_path, (args.width, OUT_H))
    total_sec = 0.0
    for npz, info, continuous, label_src in jobs:
        frame_probs, poses = predict_video(model, npz, config["method"], len(class_names), device,
                                          config.get("feature", "pos"))
        valid = ~np.isnan(frame_probs).any(1)
        df = pd.DataFrame(frame_probs, columns=[f"p_{c}" for c in class_names])
        df.insert(0, "frame", np.arange(len(df)))
        df.insert(1, "pred", [class_names[int(np.argmax(p))] if v else "" for p, v in zip(frame_probs, valid)])

        if continuous:
            # several actions in one clip: true label per time range (or none)
            clip_start = info[1] if info else find_video(npz)[1]
            true_label = (load_segment_labels(label_src, len(df), clip_start, class_names)
                          if label_src is not None else [None] * len(df))
            df.insert(1, "time_sec", clip_start + df["frame"] / FPS)
            df.insert(2, "true", [c or "" for c in true_label])
        else:
            true_label = npz.parent.name if npz.parent.name in class_names else None
        df.to_csv(out_dir / f"{npz.stem}_frames.csv", index=False)
        total_sec += len(df) / FPS

        video = render(writer, npz, frame_probs, poses, class_names, true_label, info)

        mean_p = np.nanmean(frame_probs[valid], 0) if valid.any() else np.zeros(len(class_names))
        pred = class_names[int(np.argmax(mean_p))]
        bg = "video" if video else "skeleton"
        if continuous:
            has_true = valid & (df["true"] != "").to_numpy()
            acc = (df.loc[has_true, "pred"] == df.loc[has_true, "true"]).mean() \
                if has_true.any() else float("nan")
            print(f"{npz.name}: continuous demo, {len(df) / FPS:.1f}s, "
                  f"frame accuracy on labelled ranges = {acc:.2f}, background = {bg}")
            if has_true.any():
                d = df[has_true]
                print(pd.crosstab(d["true"], d["pred"], rownames=["true"], colnames=["pred"]))
            if not has_true.any() or (d["pred"] == d["true"]).all():
                print("  NOTE: the guide asks for at least one failure scene in the demo.")
        else:
            acc = (df.loc[valid, "pred"] == true_label).mean() if true_label and valid.any() else float("nan")
            print(f"{npz.parent.name}/{npz.name}: video-level pred = {pred} "
                  f"({mean_p.max() * 100:.0f}%), frame accuracy = {acc:.2f}, background = {bg}")

        if args.unity:
            export_unity_csv(poses, out_dir / f"{npz.stem}_{pred}_unity.csv")

    writer.release()
    print(f"\nDemo length: {total_sec:.0f} s ({int(total_sec // 60)}:{int(total_sec % 60):02d})")
    if not 60 <= total_sec <= 180:
        print("  WARNING: the guide asks for a 1-3 minute demo video.")

    # re-encode to H.264 so the MP4 plays everywhere (needs ffmpeg)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_path),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-pix_fmt", "yuv420p", str(out_path)], check=True)
        tmp_path.unlink()
    else:
        tmp_path.replace(out_path)
    print(f"\nDemo video -> {out_path}")


if __name__ == "__main__":
    main()
