"""
Test: Patch Embedding Layer
============================
Verifies that the Conv2d-based patch embedding correctly:
  1. Converts an image [B, C, H, W] into a grid of patches [B, embed_dim, grid_h, grid_w]
  2. Produces the correct number of patches (img_size // patch_size) ** 2
  3. Output embed_dim matches configuration

Run:  python -m tests.test_patch_embed
"""

import torch
import torch.nn as nn


def test_patch_embed():
    print("=" * 60)
    print("TEST: Patch Embedding Layer")
    print("=" * 60)

    # ---- Configuration ----
    configs = [
        {"img_size": 64, "patch_size": 16, "in_chans": 1, "embed_dim": 768, "batch_size": 2},
        {"img_size": 64, "patch_size": 8,  "in_chans": 1, "embed_dim": 384, "batch_size": 4},
        {"img_size": 224, "patch_size": 16, "in_chans": 3, "embed_dim": 768, "batch_size": 1},
        {"img_size": 128, "patch_size": 16, "in_chans": 3, "embed_dim": 512, "batch_size": 2},
    ]

    all_passed = True

    for i, cfg in enumerate(configs):
        print(f"\n--- Config {i+1}: img={cfg['img_size']}, patch={cfg['patch_size']}, "
              f"chans={cfg['in_chans']}, embed={cfg['embed_dim']}, batch={cfg['batch_size']} ---")

        patch_embed = nn.Conv2d(
            in_channels=cfg["in_chans"],
            out_channels=cfg["embed_dim"],
            kernel_size=cfg["patch_size"],
            stride=cfg["patch_size"],
        )

        x = torch.randn(cfg["batch_size"], cfg["in_chans"], cfg["img_size"], cfg["img_size"])
        print(f"  Input shape:        {x.shape}")

        # Raw conv output
        out = patch_embed(x)
        print(f"  Conv output shape:  {out.shape}")

        expected_grid = cfg["img_size"] // cfg["patch_size"]
        assert out.shape == (cfg["batch_size"], cfg["embed_dim"], expected_grid, expected_grid), \
            f"  FAIL: Expected {(cfg['batch_size'], cfg['embed_dim'], expected_grid, expected_grid)}"

        # Flatten to sequence: [B, embed_dim, grid_h * grid_w] -> [B, num_patches, embed_dim]
        out_seq = out.flatten(2).transpose(1, 2)
        expected_num_patches = expected_grid ** 2
        print(f"  Flattened seq shape: {out_seq.shape}")
        assert out_seq.shape == (cfg["batch_size"], expected_num_patches, cfg["embed_dim"]), \
            f"  FAIL: Expected {(cfg['batch_size'], expected_num_patches, cfg['embed_dim'])}"

        print(f"  ✅ PASSED — {expected_num_patches} patches of dim {cfg['embed_dim']}")

    print("\n" + "=" * 60)
    print("ALL PATCH EMBEDDING TESTS PASSED ✅" if all_passed else "SOME TESTS FAILED ❌")
    print("=" * 60)


if __name__ == "__main__":
    test_patch_embed()
