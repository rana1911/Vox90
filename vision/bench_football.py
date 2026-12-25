"""Roboflow's football pipeline (roboflow/sports) on the RTX 3050.

Times every stage, one frame at a time: player detection (1280 px), ByteTrack,
SigLIP team classification, pitch keypoints + homography, sliced ball detection.
Prints ms per stage, fps and peak VRAM, and saves logs/day1_football_bench.json.

Three changes from Roboflow's examples/soccer/main.py, on purpose:
  * Teams are fitted on the first 30 s, as a live match would force
    (the example scans the whole video first).
  * ByteTrack comes from the `trackers` package (supervision 0.34 removed sv.ByteTrack).
  * Frames with fewer than 4 pitch keypoints are counted instead of crashing.

Usage:
    python vision/bench_football.py
    python vision/bench_football.py --max-frames 300     # quick run
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from trackers import ByteTrackTracker
from ultralytics import YOLO
from sports.common.ball import BallTracker
from sports.common.team import TeamClassifier
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration  # Roboflow's name, not ours

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data" / "football_example"
PLAYER_ID = 2            # class id of outfield players in Roboflow's model
FIT_SECONDS = 30         # team classifier is fitted on this much of the start
WARMUP = 10              # first frames are slow (CUDA setup); left out of the stats
RADAR = ["detect", "track", "teams", "pitch"]   # the example's RADAR mode
STAGES = RADAR + ["ball"]


def load(name):
    path = MODELS / name
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run: python scripts/get_test_clip.py")
    return YOLO(str(path)).to(DEVICE)


def stats(values):
    a = np.asarray(values)
    return {"mean_ms": round(float(a.mean()), 1), "p50_ms": round(float(np.percentile(a, 50)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1)}


parser = argparse.ArgumentParser(description="Benchmark Roboflow's football pipeline")
parser.add_argument("--video", type=Path, default=ROOT / "data" / "test_clip_2min.mp4")
parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
parser.add_argument("--log", type=Path, default=ROOT / "logs" / "day1_football_bench.json")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CUDA = DEVICE == "cuda"
if not CUDA:
    print("WARNING: no CUDA, running on CPU. Run vision/env_check.py to see why.")
if not args.video.exists():
    sys.exit(f"Missing {args.video}. Run: python scripts/get_test_clip.py")

info = sv.VideoInfo.from_video_path(str(args.video))
fps_clip = info.fps or 25
print(f"Clip    {args.video.name}: {info.width}x{info.height}, {fps_clip} fps, {info.total_frames} frames")
print(f"Device  {torch.cuda.get_device_name(0) if CUDA else 'CPU'}")

player_model = load("football-player-detection.pt")
pitch_model = load("football-pitch-detection.pt")
ball_model = load("football-ball-detection.pt")


def detect(frame):
    return sv.Detections.from_ultralytics(player_model(frame, imgsz=1280, verbose=False)[0])


# Fit the team classifier on one frame per second from the first 30 s.
teams = TeamClassifier(device=DEVICE)
start, crops = time.perf_counter(), []
fit_end = min(int(FIT_SECONDS * fps_clip), info.total_frames)   # short clips: use them whole
for frame in sv.get_video_frames_generator(str(args.video), stride=round(fps_clip), end=fit_end):
    d = detect(frame)
    if len(d):
        crops += [sv.crop_image(frame, xyxy) for xyxy in d[d.class_id == PLAYER_ID].xyxy]
crops = [c for c in crops if c.size]
if len(crops) < 10:
    sys.exit(f"Only {len(crops)} player crops to fit teams on; is this a match clip?")
teams.fit(crops)
fit_s = round(time.perf_counter() - start, 1)
print(f"Teams   fitted on {len(crops)} crops in {fit_s} s")

tracker = ByteTrackTracker(track_activation_threshold=0.25, minimum_consecutive_frames=3,
                           lost_track_buffer=30, frame_rate=fps_clip)
slicer = sv.InferenceSlicer(
    callback=lambda tile: sv.Detections.from_ultralytics(ball_model(tile, imgsz=640, verbose=False)[0]),
    overlap_filter=sv.OverlapFilter.NONE, slice_wh=(640, 640))
ball_tracker = BallTracker(buffer_size=20)
pitch_vertices = np.array(SoccerPitchConfiguration().vertices, dtype=np.float32)

times = defaultdict(list)    # stage -> ms per measured frame
counts = defaultdict(int)


def timed(stage, frame_no, fn):
    """Run fn and record its ms. GPU work is asynchronous, so synchronize first."""
    if CUDA:
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if CUDA:
        torch.cuda.synchronize()
    if frame_no > WARMUP:
        times[stage].append((time.perf_counter() - t) * 1000)
    return out


def classify(frame, dets):
    players = dets[dets.class_id == PLAYER_ID] if len(dets) else dets
    crops = [c for c in (sv.crop_image(frame, xyxy) for xyxy in players.xyxy) if c.size]
    return teams.predict(crops) if crops else []


def homography(frame, dets):
    kp = sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0])
    if not len(kp.xy):
        return False
    visible = (kp.xy[0][:, 0] > 1) & (kp.xy[0][:, 1] > 1)
    if visible.sum() < 4:
        return False
    vt = ViewTransformer(source=kp.xy[0][visible].astype(np.float32), target=pitch_vertices[visible])
    if len(dets):
        vt.transform_points(dets.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    return True


def track(dets):
    dets = tracker.update(dets)
    return dets[dets.tracker_id != -1] if len(dets) else dets   # -1 = not confirmed yet


if CUDA:
    torch.cuda.reset_peak_memory_stats()
cap = cv2.VideoCapture(str(args.video))
n = 0
print("Running...", flush=True)
while not (args.max_frames and n >= args.max_frames):
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    dets = timed("detect", n, lambda: detect(frame))
    dets = timed("track", n, lambda: track(dets))
    timed("teams", n, lambda: classify(frame, dets))
    if timed("pitch", n, lambda: homography(frame, dets)):
        counts["frames_with_homography"] += 1
    ball = timed("ball", n, lambda: ball_tracker.update(slicer(frame).with_nms(threshold=0.1)))
    if len(ball):
        counts["frames_with_ball"] += 1
    if n % 250 == 0:
        print(f"  {n} frames", flush=True)
cap.release()

if not times["detect"]:
    sys.exit(f"Only {n} frames, nothing measured after the {WARMUP} warm-up frames.")

per_stage = {s: stats(times[s]) for s in STAGES}
frame_ms = np.sum([times[s] for s in STAGES], axis=0)
radar_ms = np.sum([times[s] for s in RADAR], axis=0)
report = {
    "device": torch.cuda.get_device_name(0) if CUDA else "cpu",
    "clip": args.video.name, "frames": n, "clip_fps": fps_clip,
    "team_fit_s": fit_s,
    "per_stage": per_stage,
    "pipeline_fps": round(1000 / float(frame_ms.mean()), 2),
    "radar_mode_fps": round(1000 / float(radar_ms.mean()), 2),
    "peak_vram_mib": round(torch.cuda.max_memory_reserved() / 2**20) if CUDA else None,
    "total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20) if CUDA else None,
    "homography_pct": round(100 * counts["frames_with_homography"] / n),
    "ball_found_pct": round(100 * counts["frames_with_ball"] / n),
}

print("\nStage     mean    p50    p95  (ms per frame)")
for s, st in per_stage.items():
    print(f"  {s:<7}{st['mean_ms']:>6}{st['p50_ms']:>7}{st['p95_ms']:>7}")
print(f"\nAll stages   {report['pipeline_fps']} fps (the plan needs 10 fps live)")
print(f"Without ball {report['radar_mode_fps']} fps (the example's RADAR mode)")
if CUDA:
    print(f"Peak VRAM    {report['peak_vram_mib']} of {report['total_vram_mib']} MiB")
print(f"Homography   {report['homography_pct']}% of frames, ball found in {report['ball_found_pct']}%")

args.log.parent.mkdir(parents=True, exist_ok=True)
args.log.write_text(json.dumps(report, indent=2))
print(f"Saved        {args.log.name}")