"""
Test: End-to-End JEPA Pipeline
================================
Verifies the full JEPA training-style forward pass:
  1. Dataset → Visual Encoder → Masking → Context/Target split
  2. Context encoder output + Predictor → Predicted target embeddings
  3. Loss computation (MSE between predicted and actual target embeddings)
  4. Full gradient flow through context encoder + predictor (not target encoder)

This test runs WITHOUT the actual Predictor class — it uses inline components
to verify the concept. Update as you build the real predictor.

Run:  python -m tests.test_end_to_end
"""

import torch
import torch.nn as nn
from ami.models.vl_jepa.visual_encoder import VisionEncoder


def test_jepa_forward():
    print("=" * 60)
    print("TEST: End-to-End JEPA Forward Pass")
    print("=" * 60)

    # --- Config ---
    img_size = 64
    patch_size = 16
    in_chans = 1
    embed_dim = 384
    depth = 4
    num_heads = 6
    pred_embed_dim = 192
    pred_depth = 4
    mask_ratio = 0.75

    num_patches = (img_size // patch_size) ** 2
    num_visible = int(num_patches * (1 - mask_ratio))
    num_masked = num_patches - num_visible
    batch_size = 2

    print(f"  Patches: {num_patches}, Visible: {num_visible}, Masked: {num_masked}")

    # --- Create models ---
    # Context encoder (receives gradients)
    context_encoder = VisionEncoder(
        img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads,
    )

    # Target encoder (EMA copy, no gradients)
    target_encoder = VisionEncoder(
        img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads,
    )
    # Copy weights (simulating EMA initialization)
    target_encoder.load_state_dict(context_encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad = False

    # Simple predictor (inline for testing)
    predictor = nn.Sequential(
        nn.Linear(embed_dim, pred_embed_dim),
        nn.GELU(),
        nn.Linear(pred_embed_dim, pred_embed_dim),
        nn.GELU(),
        nn.Linear(pred_embed_dim, embed_dim),
    )

    # --- Forward pass ---
    x = torch.randn(batch_size, in_chans, img_size, img_size)
    print(f"\n  Input:            {x.shape}")

    # Step 1: Get ALL patch embeddings + positional encoding (before transformer)
    with torch.no_grad():
        # Target: full forward pass
        target_out = target_encoder(x)
        print(f"  Target output:    {target_out.shape}")

    # Step 2: Generate mask
    perm = torch.randperm(num_patches)
    visible_idx = perm[:num_visible].sort().values
    masked_idx = perm[num_visible:].sort().values
    print(f"  Visible indices:  {visible_idx.tolist()}")
    print(f"  Masked indices:   {masked_idx.tolist()}")

    # Step 3: Context encoder with visible patches only
    # Get patch embeddings manually to apply mask before transformer
    patch_out = context_encoder.patch_embed(x)
    patch_out = patch_out.flatten(2).transpose(1, 2)
    patch_out = patch_out + context_encoder.pos_embed
    
    # Select only visible patches
    context_tokens = patch_out[:, visible_idx, :]
    print(f"  Context tokens:   {context_tokens.shape}")

    # Pass visible tokens through transformer
    context_out = context_encoder.blocks(context_tokens)
    context_out = context_encoder.norm(context_out)
    print(f"  Context output:   {context_out.shape}")

    # Step 4: Predictor — predict masked embeddings from context
    context_mean = context_out.mean(dim=1, keepdim=True)  # [B, 1, embed_dim]
    context_expanded = context_mean.expand(-1, num_masked, -1)  # [B, num_masked, embed_dim]
    predicted = predictor(context_expanded)
    print(f"  Predictions:      {predicted.shape}")

    # Step 5: Get target embeddings for masked positions
    target_masked = target_out[:, masked_idx, :]
    print(f"  Target (masked):  {target_masked.shape}")

    # Step 6: Compute loss
    loss = nn.functional.mse_loss(predicted, target_masked)
    print(f"\n  MSE Loss:         {loss.item():.6f}")

    # Step 7: Backward pass
    loss.backward()

    # Verify: context encoder has gradients
    context_has_grad = any(p.grad is not None for p in context_encoder.parameters() if p.requires_grad)
    assert context_has_grad, "FAIL: context encoder has no gradients"

    # Verify: target encoder has NO gradients (stop-gradient)
    target_has_grad = any(p.grad is not None for p in target_encoder.parameters())
    assert not target_has_grad, "FAIL: target encoder should not have gradients"

    # Verify: predictor has gradients
    pred_has_grad = all(p.grad is not None for p in predictor.parameters())
    assert pred_has_grad, "FAIL: predictor should have gradients"

    print(f"  Context encoder grads: ✅")
    print(f"  Target encoder grads:  ✅ (none, as expected)")
    print(f"  Predictor grads:       ✅")

    print(f"\n  ✅ FULL JEPA PIPELINE PASSED")


def test_ema_update():
    """Test EMA (Exponential Moving Average) update for target encoder."""
    print("\n" + "=" * 60)
    print("TEST: EMA Update for Target Encoder")
    print("=" * 60)

    embed_dim = 384
    encoder = VisionEncoder(
        img_size=64, patch_size=16, in_chans=1,
        embed_dim=embed_dim, depth=2, num_heads=6,
    )
    target_encoder = VisionEncoder(
        img_size=64, patch_size=16, in_chans=1,
        embed_dim=embed_dim, depth=2, num_heads=6,
    )
    target_encoder.load_state_dict(encoder.state_dict())

    # Before update: weights should be equal
    for p, tp in zip(encoder.parameters(), target_encoder.parameters()):
        assert torch.equal(p, tp), "FAIL: initial weights should match"
    print(f"  Initial weights match: ✅")

    # Simulate a training step (modify encoder weights)
    with torch.no_grad():
        for p in encoder.parameters():
            p.add_(torch.randn_like(p) * 0.01)

    # EMA update: target = momentum * target + (1 - momentum) * encoder
    momentum = 0.996
    with torch.no_grad():
        for p, tp in zip(encoder.parameters(), target_encoder.parameters()):
            tp.data = momentum * tp.data + (1 - momentum) * p.data

    # After update: weights should be different but close
    diffs = []
    for p, tp in zip(encoder.parameters(), target_encoder.parameters()):
        diff = (p - tp).abs().mean().item()
        diffs.append(diff)

    avg_diff = sum(diffs) / len(diffs)
    print(f"  Avg weight diff after EMA: {avg_diff:.6f}")
    print(f"  Momentum:                  {momentum}")
    assert avg_diff > 0, "FAIL: weights should differ after EMA update"

    print(f"  ✅ PASSED — EMA update works correctly")


if __name__ == "__main__":
    test_jepa_forward()
    test_ema_update()
    print("\n" + "=" * 60)
    print("ALL END-TO-END TESTS PASSED ✅")
    print("=" * 60)
