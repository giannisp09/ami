"""
Test: Masking Logic
====================
Verifies the masking mechanism used in JEPA training:
  1. Generating block masks on a patch grid
  2. Applying masks to token sequences (removing or zeroing out)
  3. Context encoder gets fewer tokens, target encoder keeps all
  4. Shape consistency after masking

Run:  python -m tests.test_masking
"""

import torch
import torch.nn as nn
from ami.models.vl_jepa.visual_encoder import VisionEncoder


def test_random_mask_generation():
    """Test generating random block masks for patches."""
    print("=" * 60)
    print("TEST: Random Mask Generation")
    print("=" * 60)

    num_patches = 16  # 4x4 grid for 64x64 image with patch_size=16
    grid_size = int(num_patches ** 0.5)
    batch_size = 2
    mask_ratio = 0.75  # Mask 75% of patches (JEPA typically masks large portions)

    num_masked = int(num_patches * mask_ratio)
    num_visible = num_patches - num_masked

    print(f"  Grid size:      {grid_size}x{grid_size} = {num_patches} patches")
    print(f"  Mask ratio:     {mask_ratio} ({num_masked} masked, {num_visible} visible)")

    # Generate random mask indices per sample in batch
    masks = []
    for b in range(batch_size):
        perm = torch.randperm(num_patches)
        visible_indices = perm[:num_visible].sort().values
        masked_indices = perm[num_visible:].sort().values
        masks.append({
            "visible": visible_indices,
            "masked": masked_indices,
        })
        print(f"  Sample {b} visible: {visible_indices.tolist()}")
        print(f"  Sample {b} masked:  {masked_indices.tolist()}")

    # Verify counts
    for b, m in enumerate(masks):
        assert len(m["visible"]) == num_visible, f"FAIL: wrong visible count for sample {b}"
        assert len(m["masked"]) == num_masked, f"FAIL: wrong masked count for sample {b}"
        # Verify no overlap
        combined = torch.cat([m["visible"], m["masked"]]).sort().values
        assert torch.equal(combined, torch.arange(num_patches)), "FAIL: visible + masked != all patches"

    print(f"  ✅ PASSED — Mask generation is correct")


def test_apply_mask_to_tokens():
    """Test applying mask to remove tokens from the sequence."""
    print("\n" + "=" * 60)
    print("TEST: Apply Mask to Token Sequence")
    print("=" * 60)

    num_patches = 16
    embed_dim = 384
    mask_ratio = 0.75
    num_visible = int(num_patches * (1 - mask_ratio))

    # Simulate patch tokens
    tokens = torch.randn(1, num_patches, embed_dim)
    print(f"  Full tokens shape:   {tokens.shape}")

    # Generate mask
    perm = torch.randperm(num_patches)
    visible_indices = perm[:num_visible].sort().values

    # Apply mask by selecting visible tokens
    visible_tokens = tokens[:, visible_indices, :]
    print(f"  Visible tokens shape: {visible_tokens.shape}")

    expected_shape = (1, num_visible, embed_dim)
    assert visible_tokens.shape == expected_shape, \
        f"FAIL: Expected {expected_shape}, got {visible_tokens.shape}"

    print(f"  ✅ PASSED — Masked tokens removed, {num_visible} visible remain")


def test_context_vs_target():
    """
    In JEPA training:
    - Context encoder processes VISIBLE tokens (fewer tokens = faster)
    - Target encoder processes ALL tokens (but with no gradient)
    """
    print("\n" + "=" * 60)
    print("TEST: Context vs Target Encoder Token Counts")
    print("=" * 60)

    img_size = 64
    patch_size = 16
    in_chans = 1
    embed_dim = 384
    depth = 4
    num_heads = 6
    num_patches = (img_size // patch_size) ** 2
    mask_ratio = 0.75
    num_visible = int(num_patches * (1 - mask_ratio))

    print(f"  Total patches:   {num_patches}")
    print(f"  Visible patches: {num_visible}")
    print(f"  Masked patches:  {num_patches - num_visible}")

    # Create encoder
    encoder = VisionEncoder(
        img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads,
    )
    encoder.eval()

    x = torch.randn(2, in_chans, img_size, img_size)

    # Target encoder: full tokens
    with torch.no_grad():
        target_out = encoder(x)
    print(f"  Target output:   {target_out.shape}")
    assert target_out.shape == (2, num_patches, embed_dim)

    # Context encoder: would receive only visible tokens
    # (This tests the concept — actual masking in forward() depends on your apply_mask impl)
    # For now we simulate by manually selecting visible tokens after patch embed
    with torch.no_grad():
        # Get patch embeddings
        patch_out = encoder.patch_embed(x)
        patch_out = patch_out.flatten(2).transpose(1, 2)
        patch_out = patch_out + encoder.pos_embed

        # Apply mask
        perm = torch.randperm(num_patches)
        visible_indices = perm[:num_visible].sort().values
        context_tokens = patch_out[:, visible_indices, :]
        print(f"  Context tokens:  {context_tokens.shape}")

        # Pass through transformer (this works because attention is flexible on seq_len)
        context_out = encoder.blocks(context_tokens)
        context_out = encoder.norm(context_out)
        print(f"  Context output:  {context_out.shape}")

    assert context_out.shape == (2, num_visible, embed_dim)
    print(f"  ✅ PASSED — Context encoder handles fewer tokens correctly")


if __name__ == "__main__":
    test_random_mask_generation()
    test_apply_mask_to_tokens()
    test_context_vs_target()
    print("\n" + "=" * 60)
    print("ALL MASKING TESTS PASSED ✅")
    print("=" * 60)
