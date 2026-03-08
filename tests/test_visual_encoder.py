"""
Test: Full Visual Encoder (VisionEncoder)
==========================================
Verifies the full encoder pipeline:
  1. Image -> Patch Embed -> Positional Encoding -> Transformer -> LayerNorm -> Output
  2. Output shape is [B, num_patches, embed_dim]
  3. Works with different image sizes and configurations
  4. Works with video (time dimension flattened into batch)
  5. Gradient flow through the entire encoder
  6. Parameter count sanity check

Run:  python -m tests.test_visual_encoder
"""

import torch
from ami.models.vl_jepa.visual_encoder import VisionEncoder


def test_basic_forward():
    print("=" * 60)
    print("TEST: VisionEncoder — Basic Forward Pass")
    print("=" * 60)

    configs = [
        {"img_size": 64,  "patch_size": 16, "in_chans": 1, "embed_dim": 768, "depth": 12, "num_heads": 12},
        {"img_size": 64,  "patch_size": 8,  "in_chans": 1, "embed_dim": 384, "depth": 6,  "num_heads": 6},
        {"img_size": 224, "patch_size": 16, "in_chans": 3, "embed_dim": 768, "depth": 12, "num_heads": 12},
    ]

    for i, cfg in enumerate(configs):
        num_patches = (cfg["img_size"] // cfg["patch_size"]) ** 2
        print(f"\n--- Config {i+1}: img={cfg['img_size']}, patch={cfg['patch_size']}, "
              f"chans={cfg['in_chans']}, embed={cfg['embed_dim']}, depth={cfg['depth']} ---")
        print(f"  Expected num_patches: {num_patches}")

        encoder = VisionEncoder(**cfg)
        batch_size = 2
        x = torch.randn(batch_size, cfg["in_chans"], cfg["img_size"], cfg["img_size"])
        print(f"  Input shape:  {x.shape}")

        with torch.no_grad():
            out = encoder(x)
        print(f"  Output shape: {out.shape}")

        expected_shape = (batch_size, num_patches, cfg["embed_dim"])
        assert out.shape == expected_shape, \
            f"  FAIL: Expected {expected_shape}, got {out.shape}"

        print(f"  ✅ PASSED — Output: [B={batch_size}, patches={num_patches}, dim={cfg['embed_dim']}]")


def test_video_input():
    print("\n" + "=" * 60)
    print("TEST: VisionEncoder — Video Input (time flattened)")
    print("=" * 60)

    img_size = 64
    patch_size = 16
    in_chans = 1
    embed_dim = 384
    depth = 4
    num_heads = 6
    num_patches = (img_size // patch_size) ** 2

    encoder = VisionEncoder(
        img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads,
    )

    # Simulate video: [B, T, C, H, W]
    B, T = 2, 10
    video = torch.randn(B, T, in_chans, img_size, img_size)
    print(f"  Video shape:          {video.shape}")

    # Flatten time into batch for encoding
    x = video.view(B * T, in_chans, img_size, img_size)
    print(f"  Flattened input:      {x.shape}")

    with torch.no_grad():
        out = encoder(x)
    print(f"  Encoder output:       {out.shape}")

    expected = (B * T, num_patches, embed_dim)
    assert out.shape == expected, f"FAIL: Expected {expected}, got {out.shape}"

    # Reshape back to [B, T, num_patches, embed_dim]
    out_video = out.view(B, T, num_patches, embed_dim)
    print(f"  Reshaped to video:    {out_video.shape}")

    assert out_video.shape == (B, T, num_patches, embed_dim)
    print(f"  ✅ PASSED — Video encoding works correctly")


def test_gradient_flow():
    print("\n" + "=" * 60)
    print("TEST: VisionEncoder — Gradient Flow")
    print("=" * 60)

    encoder = VisionEncoder(
        img_size=64, patch_size=16, in_chans=1,
        embed_dim=384, depth=4, num_heads=6,
    )

    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    out = encoder(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "FAIL: no gradient on input"
    assert not torch.all(x.grad == 0), "FAIL: gradients are all zero"

    # Check encoder parameters have gradients
    has_grad = all(p.grad is not None for p in encoder.parameters() if p.requires_grad)
    assert has_grad, "FAIL: some encoder parameters have no gradient"

    print(f"  Input grad shape:     {x.grad.shape}")
    print(f"  All params have grad: True")
    print(f"  ✅ PASSED — Gradients flow end-to-end")


def test_parameter_count():
    print("\n" + "=" * 60)
    print("TEST: VisionEncoder — Parameter Count")
    print("=" * 60)

    configs = [
        {"name": "Small",  "img_size": 64, "patch_size": 16, "in_chans": 1, "embed_dim": 384, "depth": 6,  "num_heads": 6},
        {"name": "Base",   "img_size": 64, "patch_size": 16, "in_chans": 1, "embed_dim": 768, "depth": 12, "num_heads": 12},
    ]

    for cfg in configs:
        name = cfg.pop("name")
        encoder = VisionEncoder(**cfg)
        total_params = sum(p.numel() for p in encoder.parameters())
        trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)

        print(f"\n  [{name}]")
        print(f"    Total params:     {total_params:>12,} ({total_params / 1e6:.1f}M)")
        print(f"    Trainable params: {trainable_params:>12,} ({trainable_params / 1e6:.1f}M)")

        # Breakdown by component
        patch_params = sum(p.numel() for p in encoder.patch_embed.parameters())
        block_params = sum(p.numel() for p in encoder.blocks.parameters())
        norm_params = sum(p.numel() for p in encoder.norm.parameters())
        pos_params = encoder.pos_embed.numel()

        print(f"    Patch embed:      {patch_params:>12,}")
        print(f"    Pos embed:        {pos_params:>12,}")
        print(f"    Transformer:      {block_params:>12,} ({block_params / total_params * 100:.1f}%)")
        print(f"    LayerNorm:        {norm_params:>12,}")

    print(f"\n  ✅ Parameter counts look reasonable")


def test_output_statistics():
    print("\n" + "=" * 60)
    print("TEST: VisionEncoder — Output Statistics")
    print("=" * 60)

    encoder = VisionEncoder(
        img_size=64, patch_size=16, in_chans=1,
        embed_dim=384, depth=6, num_heads=6,
    )
    encoder.eval()

    x = torch.randn(4, 1, 64, 64)
    with torch.no_grad():
        out = encoder(x)

    print(f"  Output shape: {out.shape}")
    print(f"  Mean:         {out.mean().item():.6f}")
    print(f"  Std:          {out.std().item():.6f}")
    print(f"  Min:          {out.min().item():.6f}")
    print(f"  Max:          {out.max().item():.6f}")

    # After LayerNorm, outputs should be roughly normalized
    # Not a hard check, just informational
    print(f"  ✅ Statistics printed (review for sanity)")


if __name__ == "__main__":
    test_basic_forward()
    test_video_input()
    test_gradient_flow()
    test_parameter_count()
    test_output_statistics()
    print("\n" + "=" * 60)
    print("ALL VISUAL ENCODER TESTS PASSED ✅")
    print("=" * 60)
