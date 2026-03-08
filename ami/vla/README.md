# VLA — Vision-Language-Action for Robotics

Exploration and learning module for building VLA models, from simulation to real PiCar-B deployment.

## Quick Start

```bash
# Install VLA dependencies
uv pip install -e ".[vla]"

# Test the tiny VLA model (no extra deps needed, just PyTorch)
uv run python ami/vla/tiny_vla.py

# Test the PiCar dataset pipeline (creates synthetic demos)
uv run python ami/vla/picar_dataset.py

# Explore a LeRobot dataset (requires VLA deps)
uv run python ami/vla/explore_lerobot.py
```

## Files

| File | Description |
|------|-------------|
| `tiny_vla.py` | From-scratch VLA model (~10M params): CNN encoder → cross-attention fusion → action head |
| `picar_dataset.py` | PyTorch Dataset for PiCar demos, with synthetic data generation and action normalization |
| `explore_lerobot.py` | Load and inspect LeRobot datasets (PushT), visualize episodes, print stats |

## Architecture (tiny_vla.py)

```
Image (128×128) → CNN Encoder → 64 visual tokens (256-dim)
                                      ↓
Text "turn left" → Language Encoder → cross-attention fusion
                                      ↓
                               Action Head (MLP)
                                      ↓
                          [speed, steering] × 4 steps
```

## Learning Path

1. **Play** — Run `tiny_vla.py` to see shapes and parameter counts
2. **Explore** — Run `explore_lerobot.py` to inspect real robot data
3. **Train in sim** — Use LeRobot to train ACT/Diffusion Policy on PushT
4. **Collect** — Teleoperate PiCar, record with `picar_dataset.py`
5. **Deploy** — Train TinyVLA on real data, export to ONNX, run on Pi
