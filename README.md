# Vox90

A live AI football commentator. It watches a match on your screen and calls it aloud in real time.

**Status:** early development.

## How it works

```
screen capture → detection + tracking → teams → pitch mapping → game state
      → event engine (Go) → commentary lines → voice
```

- **Vision (Python):** finds players, referees and the ball, tracks them, splits players into teams and maps them onto the pitch.
- **Event engine (Go):** turns the game state into events such as passes, shots and goals.
- **Voice (Python):** speaks the commentary. Big moments use pre-recorded clips so they land within about a second.

## Repository layout

```
vision/   capture, detection, tracking, teams, pitch mapping
engine/   event engine and commentary queue (Go)
voice/    text-to-speech server and clip bank
train/    training notebooks
scripts/  setup helpers
logs/     benchmark results (JSON)
data/     models and clips (not committed)
```

## Setup

Requires Python 3.11+ and an NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

Install PyTorch with CUDA from https://pytorch.org/get-started/locally/ first (a plain `pip install torch` on Windows is CPU-only), then:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python vision/env_check.py          # CUDA status, GPU, VRAM -> logs/env.json
python scripts/get_test_clip.py     # example models + 2-minute test clip
python vision/bench_football.py     # per-stage timings, fps, peak VRAM -> logs/baseline_bench.json
```

To make the test clip from your own recording instead of the sample clips:

```bash
python scripts/get_test_clip.py --source match.mp4 --start 600
```

## Acknowledgements

The baseline benchmark uses models and code from [roboflow/sports](https://github.com/roboflow/sports) and its sample clips.