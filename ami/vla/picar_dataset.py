"""
PiCar Dataset — Data Collection & Loading for Adeept PiCar-B
=============================================================

This module provides:
1. A PyTorch Dataset for loading PiCar teleoperation demos
2. A utility to save collected demos during teleoperation
3. Action normalization helpers

Data format (each demo is a folder):
    demo_000/
        frames/
            000000.jpg
            000001.jpg
            ...
        actions.json  (list of {speed, steering, timestamp})
        metadata.json (language instruction, demo info)

Run this file directly to see a demo with synthetic data:
    uv run python ami/vla/picar_dataset.py

When ready to collect real data on PiCar:
    1. SSH into your Raspberry Pi
    2. Run the data collection script (see collect_demo() below)
    3. Transfer data to your training machine
    4. Train with the TinyVLA model
"""

import json
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Tuple
import time


# ═══════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════

@dataclass
class PiCarDataConfig:
    """Configuration for PiCar dataset."""
    data_dir: str = "data/picar_demos"
    img_size: int = 128              # resize frames to this
    action_dim: int = 2              # [speed, steering]
    action_chunk_size: int = 4       # predict K future actions
    fps: int = 10                    # recording framerate
    max_instruction_len: int = 32    # max tokenized instruction length


# ═══════════════════════════════════════════════════════════════════
#  Action Normalization
# ═══════════════════════════════════════════════════════════════════

class ActionNormalizer:
    """
    Normalizes actions to zero mean, unit variance.
    This is CRITICAL for training — raw action values have different
    scales (e.g., speed 0-100, steering -30 to 30).

    Usage:
        normalizer = ActionNormalizer()
        normalizer.fit(all_actions)          # compute stats from dataset
        normalized = normalizer.normalize(action)
        original = normalizer.denormalize(normalized)
    """
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, actions: torch.Tensor):
        """Compute normalization stats from a tensor of actions (N, action_dim)."""
        self.mean = actions.mean(dim=0)
        self.std = actions.std(dim=0)
        # Clamp std to avoid division by zero
        self.std = torch.clamp(self.std, min=1e-6)
        print(f"   Action mean: {self.mean.tolist()}")
        print(f"   Action std:  {self.std.tolist()}")

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalize actions to zero mean, unit variance."""
        if self.mean is None:
            raise RuntimeError("Call fit() first!")
        return (actions - self.mean) / self.std

    def denormalize(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert normalized actions back to original scale."""
        if self.mean is None:
            raise RuntimeError("Call fit() first!")
        return actions * self.std + self.mean

    def save(self, path: str):
        """Save normalization stats."""
        torch.save({"mean": self.mean, "std": self.std}, path)

    def load(self, path: str):
        """Load normalization stats."""
        data = torch.load(path, weights_only=True)
        self.mean = data["mean"]
        self.std = data["std"]


# ═══════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════

class PiCarDataset(Dataset):
    """
    PyTorch Dataset for PiCar teleoperation demonstrations.

    Each sample returns:
        image:       (3, H, W)                     camera frame
        action:      (action_chunk_size, action_dim) future action chunk
        instruction: str                            language instruction (optional)
        token_ids:   (max_seq_len,)                 tokenized instruction
    """
    def __init__(
        self,
        config: PiCarDataConfig,
        split: str = "train",
        split_ratio: float = 0.9,
        normalize_actions: bool = True,
    ):
        super().__init__()
        self.config = config
        self.data_dir = Path(config.data_dir)

        if not self.data_dir.exists():
            print(f"⚠️  Data directory not found: {self.data_dir}")
            print(f"   Create synthetic data with: PiCarDataset.create_synthetic_demos()")
            self.samples = []
            return

        # Discover all demos
        demo_dirs = sorted(self.data_dir.glob("demo_*"))
        if not demo_dirs:
            print(f"⚠️  No demos found in {self.data_dir}")
            self.samples = []
            return

        # Load all frame-action pairs
        self.samples = []
        all_actions = []

        for demo_dir in demo_dirs:
            actions_file = demo_dir / "actions.json"
            metadata_file = demo_dir / "metadata.json"
            frames_dir = demo_dir / "frames"

            if not actions_file.exists() or not frames_dir.exists():
                continue

            with open(actions_file) as f:
                actions = json.load(f)

            instruction = ""
            if metadata_file.exists():
                with open(metadata_file) as f:
                    metadata = json.load(f)
                    instruction = metadata.get("instruction", "")

            # Create frame-action pairs with action chunking
            frame_files = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
            for i in range(len(frame_files) - config.action_chunk_size):
                action_chunk = []
                for k in range(config.action_chunk_size):
                    if i + k < len(actions):
                        a = actions[i + k]
                        action_chunk.append([a["speed"], a["steering"]])
                    else:
                        action_chunk.append([0.0, 0.0])

                self.samples.append({
                    "frame_path": str(frame_files[i]),
                    "action_chunk": action_chunk,
                    "instruction": instruction,
                })
                all_actions.append(action_chunk[0])  # collect first action for stats

        # Split
        n = len(self.samples)
        split_idx = int(n * split_ratio)
        if split == "train":
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]

        print(f"📦 Loaded {len(self.samples)} samples ({split}) from {len(demo_dirs)} demos")

        # Fit normalizer
        self.normalizer = ActionNormalizer()
        if normalize_actions and all_actions:
            all_actions_tensor = torch.tensor(all_actions, dtype=torch.float32)
            self.normalizer.fit(all_actions_tensor)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Load and preprocess image
        image = self._load_image(sample["frame_path"])

        # Action chunk
        action_chunk = torch.tensor(sample["action_chunk"], dtype=torch.float32)
        if self.normalizer.mean is not None:
            action_chunk = self.normalizer.normalize(action_chunk)

        # Tokenize instruction (simple word-level)
        token_ids = self._tokenize(sample["instruction"])

        return {
            "image": image,
            "action": action_chunk,
            "instruction": sample["instruction"],
            "token_ids": token_ids,
        }

    def _load_image(self, path: str) -> torch.Tensor:
        """Load and preprocess a single frame."""
        try:
            import cv2
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.config.img_size, self.config.img_size))
            img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        except ImportError:
            from torchvision.io import read_image
            from torchvision.transforms import Resize
            img = read_image(path).float() / 255.0
            img = Resize((self.config.img_size, self.config.img_size))(img)
        return img

    def _tokenize(self, text: str) -> torch.Tensor:
        """Simple word-level tokenization."""
        words = text.lower().strip().split()
        # Simple hash-based tokenization (replace with real tokenizer for production)
        ids = [hash(w) % (self.config.max_instruction_len * 30) + 4 for w in words]
        ids = ids[:self.config.max_instruction_len]
        ids = ids + [0] * (self.config.max_instruction_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    @staticmethod
    def create_synthetic_demos(
        data_dir: str = "data/picar_demos",
        num_demos: int = 5,
        frames_per_demo: int = 30,
        img_size: int = 128,
    ):
        """
        Create synthetic demo data for testing the pipeline.
        Generates random images and plausible driving actions.
        """
        data_path = Path(data_dir)
        data_path.mkdir(parents=True, exist_ok=True)

        instructions = [
            "go forward",
            "turn left",
            "turn right slow",
            "follow the line",
            "avoid the obstacle",
        ]

        print(f"🎨 Creating {num_demos} synthetic demos in {data_dir}...")

        for demo_idx in range(num_demos):
            demo_dir = data_path / f"demo_{demo_idx:03d}"
            frames_dir = demo_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            # Generate synthetic frames (colored gradients, not just noise)
            actions = []
            base_color = np.random.rand(3) * 0.5 + 0.25  # Random base color

            for frame_idx in range(frames_per_demo):
                # Create a synthetic "road" image
                img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

                # Sky (top half)
                img[:img_size//2, :] = (np.array([135, 206, 235]) * (0.5 + 0.5 * base_color)).astype(np.uint8)

                # Ground (bottom half)
                img[img_size//2:, :] = (np.array([34, 139, 34]) * (0.5 + 0.5 * base_color)).astype(np.uint8)

                # "Road" (center stripe)
                road_width = img_size // 3
                road_start = (img_size - road_width) // 2
                img[img_size//2:, road_start:road_start+road_width] = [128, 128, 128]

                # Save frame
                from PIL import Image
                Image.fromarray(img).save(str(frames_dir / f"{frame_idx:06d}.jpg"))

                # Generate plausible driving actions
                t = frame_idx / frames_per_demo
                speed = 0.3 + 0.2 * np.sin(t * np.pi)  # Smooth speed changes
                steering = 0.3 * np.sin(t * 2 * np.pi)  # Gentle turns
                actions.append({
                    "speed": float(speed),
                    "steering": float(steering),
                    "timestamp": float(frame_idx / 10),  # 10 FPS
                })

            # Save actions
            with open(demo_dir / "actions.json", "w") as f:
                json.dump(actions, f, indent=2)

            # Save metadata
            with open(demo_dir / "metadata.json", "w") as f:
                json.dump({
                    "instruction": instructions[demo_idx % len(instructions)],
                    "demo_index": demo_idx,
                    "num_frames": frames_per_demo,
                    "fps": 10,
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, f, indent=2)

            print(f"   ✅ demo_{demo_idx:03d}: {frames_per_demo} frames, "
                  f"instruction='{instructions[demo_idx % len(instructions)]}'")

        print(f"\n📦 Created {num_demos} demos in {data_dir}")
        print(f"   Total frames: {num_demos * frames_per_demo}")


# ═══════════════════════════════════════════════════════════════════
#  Data Collection Helper (for use on the Raspberry Pi)
# ═══════════════════════════════════════════════════════════════════

def collect_demo_template():
    """
    Template for collecting a demo on the PiCar.

    This is a TEMPLATE — you'll need to adapt it to your PiCar's
    specific control interface. The Adeept PiCar-B uses Python
    libraries to control motors/servos.

    Run this on your Raspberry Pi:
        python ami/vla/picar_dataset.py --collect
    """
    print("""
╔══════════════════════════════════════════════════════════╗
║  PiCar Data Collection Template                         ║
╠══════════════════════════════════════════════════════════╣
║                                                         ║
║  To collect real data on your PiCar:                    ║
║                                                         ║
║  1. Install on Raspberry Pi:                            ║
║     pip install opencv-python numpy                     ║
║                                                         ║
║  2. Adapt this template for your PiCar controls:        ║
║                                                         ║
║     import cv2                                          ║
║     import json                                         ║
║     from pathlib import Path                            ║
║                                                         ║
║     # Initialize camera                                ║
║     cap = cv2.VideoCapture(0)                           ║
║     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)              ║
║     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)             ║
║                                                         ║
║     # Initialize PiCar motors                          ║
║     # from adeept_picarb import Motor, Servo            ║
║                                                         ║
║     # Teleoperate with keyboard, record frames+actions  ║
║     # Save in the format expected by PiCarDataset       ║
║                                                         ║
║  3. Transfer data to your training machine:             ║
║     scp -r pi@picar:~/data/picar_demos ./data/          ║
║                                                         ║
║  4. Train:                                              ║
║     uv run python ami/vla/tiny_vla.py                   ║
║                                                         ║
╚══════════════════════════════════════════════════════════╝
    """)


# ═══════════════════════════════════════════════════════════════════
#  Main — Demo with synthetic data
# ═══════════════════════════════════════════════════════════════════

def main():
    import sys

    if "--collect" in sys.argv:
        collect_demo_template()
        return

    print("=" * 60)
    print("  PiCar Dataset — Demo with Synthetic Data")
    print("=" * 60)

    config = PiCarDataConfig()

    # Create synthetic demos
    print()
    PiCarDataset.create_synthetic_demos(
        data_dir=config.data_dir,
        num_demos=5,
        frames_per_demo=30,
    )

    # Load dataset
    print(f"\n📦 Loading dataset...")
    dataset = PiCarDataset(config, split="train")

    if len(dataset) == 0:
        print("❌ No samples loaded. Check data directory.")
        return

    # Inspect a sample
    print(f"\n📋 Sample (index 0):")
    sample = dataset[0]
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"   {key:20s} → shape={list(value.shape)}, dtype={value.dtype}")
        else:
            print(f"   {key:20s} → {value}")

    # DataLoader test
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print(f"\n📦 Batch shapes:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(f"   {key:20s} → {list(value.shape)}")
        elif isinstance(value, (list, tuple)):
            print(f"   {key:20s} → list of {len(value)} items")

    print(f"\n✅ Dataset pipeline works!")
    print(f"\n🚀 Next: Train TinyVLA on this data:")
    print(f"   uv run python ami/vla/tiny_vla.py")


if __name__ == "__main__":
    main()
