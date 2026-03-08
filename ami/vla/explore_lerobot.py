"""
LeRobot Exploration Script
==========================

This script walks you through loading and inspecting a LeRobot dataset.
LeRobot (by Hugging Face) is the easiest way to get started with robot
learning — it bundles datasets, policies, and simulation environments.

Run:
    uv run python ami/vla/explore_lerobot.py

What this does:
    1. Downloads the PushT dataset (a 2D pushing task)
    2. Prints dataset structure and statistics
    3. Shows how observations, actions, and language are formatted
    4. Saves a sample episode as a video

Next steps after running this:
    - Train a policy: see the LeRobot docs or run:
      python -m lerobot.scripts.train --policy.type=act --env.type=pusht
    - Try other datasets: lerobot/aloha_sim, lerobot/bridge
"""

import torch
import numpy as np
from pathlib import Path


def explore_dataset():
    """Load and inspect a LeRobot dataset."""
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print("=" * 60)
        print("LeRobot is not installed!")
        print("Install VLA dependencies with:")
        print("  uv pip install -e '.[vla]'")
        print("=" * 60)
        return

    print("=" * 60)
    print("  LeRobot Dataset Explorer")
    print("=" * 60)

    # ─── Step 1: Load the PushT dataset ───
    print("\n📦 Loading PushT dataset from Hugging Face...")
    print("   (This may download ~500MB on first run)\n")

    dataset = LeRobotDataset("lerobot/pusht")

    # ─── Step 2: Dataset info ───
    print("📊 Dataset Info:")
    print(f"   Total frames:    {len(dataset)}")
    print(f"   FPS:             {dataset.fps}")
    print(f"   Features:        {list(dataset.features.keys())}")

    # Show feature details
    print("\n🔍 Feature Details:")
    for name, feature in dataset.features.items():
        print(f"   {name}: {feature}")

    # ─── Step 3: Inspect a single sample ───
    print("\n📋 Single Sample (index 0):")
    sample = dataset[0]
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"   {key:30s} → Tensor shape={list(value.shape)}, dtype={value.dtype}")
        else:
            print(f"   {key:30s} → {type(value).__name__}: {value}")

    # ─── Step 4: Show action statistics ───
    print("\n📈 Action Statistics (first 1000 samples):")
    actions = torch.stack([dataset[i]["action"] for i in range(min(1000, len(dataset)))])
    print(f"   Action shape: {list(actions.shape)}")
    print(f"   Action mean:  {actions.mean(dim=0).tolist()}")
    print(f"   Action std:   {actions.std(dim=0).tolist()}")
    print(f"   Action min:   {actions.min(dim=0).values.tolist()}")
    print(f"   Action max:   {actions.max(dim=0).values.tolist()}")

    # ─── Step 5: Save sample frames ───
    print("\n🎬 Saving sample episode frames...")
    output_dir = Path("outputs/vla_exploration")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import imageio
        frames = []
        # Get frames from the first episode (first 50 frames)
        for i in range(min(50, len(dataset))):
            sample = dataset[i]
            # Try to get the observation image
            for key in sample:
                if "image" in key or "observation.image" in key:
                    img = sample[key]
                    if isinstance(img, torch.Tensor):
                        if img.shape[0] in [1, 3]:  # CHW format
                            img = img.permute(1, 2, 0)  # → HWC
                        img_np = (img.numpy() * 255).clip(0, 255).astype(np.uint8)
                        frames.append(img_np)
                    break

        if frames:
            video_path = output_dir / "pusht_episode_sample.mp4"
            imageio.mimwrite(str(video_path), frames, fps=10)
            print(f"   ✅ Saved {len(frames)} frames to {video_path}")
        else:
            print("   ⚠️  No image observations found in this dataset format")
    except Exception as e:
        print(f"   ⚠️  Could not save video: {e}")

    # ─── Summary ───
    print("\n" + "=" * 60)
    print("  ✅ Exploration complete!")
    print("=" * 60)
    print("\n🚀 Next steps:")
    print("   1. Train an ACT policy on PushT:")
    print("      python -m lerobot.scripts.train \\")
    print("          --policy.type=act \\")
    print("          --env.type=pusht \\")
    print("          --training.num_epochs=100 \\")
    print("          --output_dir=outputs/pusht_act")
    print()
    print("   2. Try the tiny VLA model:")
    print("      uv run python ami/vla/tiny_vla.py")
    print()
    print("   3. Explore more datasets:")
    print("      - lerobot/aloha_sim_insertion_human")
    print("      - lerobot/bridge")
    print("      - lerobot/pusht_image")


if __name__ == "__main__":
    explore_dataset()
