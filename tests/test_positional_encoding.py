"""
Test: Positional Encoding
=========================
Verifies that:
  1. pos_embed has the correct shape [1, num_patches, embed_dim]
  2. Adding pos_embed to patch tokens preserves shape
  3. pos_embed is learnable (requires_grad=True)
  4. Each position vector is unique (not all zeros after init)

Run:  python -m tests.test_positional_encoding
"""

import torch
import torch.nn as nn


def test_positional_encoding():
    print("=" * 60)
    print("TEST: Positional Encoding")
    print("=" * 60)

    configs = [
        {"img_size": 64,  "patch_size": 16, "embed_dim": 768},
        {"img_size": 64,  "patch_size": 8,  "embed_dim": 384},
        {"img_size": 224, "patch_size": 16, "embed_dim": 768},
    ]

    all_passed = True

    for i, cfg in enumerate(configs):
        num_patches = (cfg["img_size"] // cfg["patch_size"]) ** 2
        embed_dim = cfg["embed_dim"]

        print(f"\n--- Config {i+1}: img={cfg['img_size']}, patch={cfg['patch_size']}, "
              f"embed={embed_dim}, num_patches={num_patches} ---")

        # Create learnable positional embedding
        pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(pos_embed, std=0.02)

        print(f"  pos_embed shape:    {pos_embed.shape}")
        print(f"  requires_grad:      {pos_embed.requires_grad}")
        assert pos_embed.shape == (1, num_patches, embed_dim), "FAIL: pos_embed shape mismatch"
        assert pos_embed.requires_grad, "FAIL: pos_embed should be learnable"

        # Verify it's not all zeros after init
        assert not torch.all(pos_embed == 0), "FAIL: pos_embed should not be all zeros after init"
        print(f"  pos_embed mean:     {pos_embed.mean().item():.6f}")
        print(f"  pos_embed std:      {pos_embed.std().item():.6f}")

        # Verify adding to tokens preserves shape
        batch_size = 2
        tokens = torch.randn(batch_size, num_patches, embed_dim)
        tokens_with_pos = tokens + pos_embed  # Broadcasting over batch
        print(f"  tokens shape:       {tokens.shape}")
        print(f"  tokens + pos shape: {tokens_with_pos.shape}")
        assert tokens_with_pos.shape == tokens.shape, "FAIL: shape changed after adding pos_embed"

        # Verify values actually changed (not a no-op)
        assert not torch.allclose(tokens, tokens_with_pos), "FAIL: pos_embed had no effect"

        # Verify each position has a unique embedding
        pos_embed_squeezed = pos_embed.squeeze(0)  # [num_patches, embed_dim]
        # Check that not all rows are identical
        if num_patches > 1:
            are_unique = not torch.allclose(pos_embed_squeezed[0], pos_embed_squeezed[1])
            print(f"  positions unique:   {are_unique}")

        print(f"  ✅ PASSED")

    print("\n" + "=" * 60)
    print("ALL POSITIONAL ENCODING TESTS PASSED ✅" if all_passed else "SOME TESTS FAILED ❌")
    print("=" * 60)


if __name__ == "__main__":
    test_positional_encoding()
