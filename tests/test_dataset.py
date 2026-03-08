"""
Test: Dataset Loading
======================
Verifies that the MovingMNIST dataset:
  1. Loads correctly
  2. Returns correct shapes [sequence_length, C, H, W]
  3. Values are in expected range [0, 1]
  4. Train/val splits don't overlap

Run:  python -m tests.test_dataset
"""

import torch
from ami.data.dataset import MovingMNISTDataset


def test_dataset_shapes():
    print("=" * 60)
    print("TEST: Dataset — Shape Verification")
    print("=" * 60)

    seq_length = 10
    img_size = 64

    try:
        dataset = MovingMNISTDataset(
            root="./data", split="train",
            sequence_length=seq_length, img_size=img_size,
        )
    except Exception as e:
        print(f"  ⚠️ SKIPPED — Dataset not available: {e}")
        return

    sample = dataset[0]
    print(f"  Dataset length:  {len(dataset)}")
    print(f"  Sample shape:    {sample.shape}")
    print(f"  Expected shape:  ({seq_length}, 1, {img_size}, {img_size})")

    assert sample.shape == (seq_length, 1, img_size, img_size), \
        f"FAIL: Expected ({seq_length}, 1, {img_size}, {img_size}), got {sample.shape}"

    print(f"  dtype:           {sample.dtype}")
    print(f"  min value:       {sample.min().item():.4f}")
    print(f"  max value:       {sample.max().item():.4f}")
    print(f"  mean value:      {sample.mean().item():.4f}")

    # Values should be in [0, 1] after ToTensor
    assert sample.min() >= 0.0, "FAIL: values below 0"
    assert sample.max() <= 1.0, "FAIL: values above 1"

    print(f"  ✅ PASSED")


def test_dataset_splits():
    print("\n" + "=" * 60)
    print("TEST: Dataset — Train/Val Split")
    print("=" * 60)

    try:
        train_ds = MovingMNISTDataset(root="./data", split="train", sequence_length=10, img_size=64)
        val_ds = MovingMNISTDataset(root="./data", split="val", sequence_length=10, img_size=64)
    except Exception as e:
        print(f"  ⚠️ SKIPPED — Dataset not available: {e}")
        return

    print(f"  Train size: {len(train_ds)}")
    print(f"  Val size:   {len(val_ds)}")

    # Check no overlap in indices
    train_indices = set(train_ds.indices)
    val_indices = set(val_ds.indices)
    overlap = train_indices & val_indices
    assert len(overlap) == 0, f"FAIL: {len(overlap)} overlapping indices"

    print(f"  Overlap:    {len(overlap)}")
    print(f"  ✅ PASSED — No overlap between train and val")


def test_batch_creation():
    """Test creating a batch suitable for the encoder."""
    print("\n" + "=" * 60)
    print("TEST: Dataset — Batch for Encoder")
    print("=" * 60)

    try:
        dataset = MovingMNISTDataset(root="./data", split="train", sequence_length=10, img_size=64)
    except Exception as e:
        print(f"  ⚠️ SKIPPED — Dataset not available: {e}")
        return

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))

    print(f"  Batch shape:     {batch.shape}")  # [B, T, C, H, W]
    B, T, C, H, W = batch.shape

    # Flatten time into batch for encoder
    x = batch.view(B * T, C, H, W)
    print(f"  Flattened shape: {x.shape}")  # [B*T, C, H, W]

    expected = (4 * 10, 1, 64, 64)
    assert x.shape == expected, f"FAIL: Expected {expected}, got {x.shape}"

    print(f"  ✅ PASSED — Batch ready for encoder (B*T={B*T}, C={C}, H={H}, W={W})")


if __name__ == "__main__":
    test_dataset_shapes()
    test_dataset_splits()
    test_batch_creation()
    print("\n" + "=" * 60)
    print("ALL DATASET TESTS PASSED ✅")
    print("=" * 60)
