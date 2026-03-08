"""
Test: Predictor Network
========================
Verifies the predictor that maps context embeddings -> predicted target embeddings.
  1. Input: context tokens (visible) + mask tokens (learnable placeholders)
  2. Output: predicted embeddings for the MASKED positions
  3. Shape consistency
  4. Gradient flow

NOTE: This test file is a SKELETON — update it as you implement predictor.py!
      The tests below show what the predictor SHOULD do and what shapes to expect.

Run:  python -m tests.test_predictor
"""

import torch
import torch.nn as nn


def test_predictor_concept():
    """
    The predictor in JEPA:
    - Takes context encoder output (visible token embeddings)
    - Takes positional info about WHICH patches were masked
    - Predicts embeddings for the masked patches
    
    Architecture is typically a lightweight transformer.
    """
    print("=" * 60)
    print("TEST: Predictor — Conceptual Shape Test")
    print("=" * 60)

    # Dimensions
    embed_dim = 384       # encoder embed dim
    pred_embed_dim = 192  # predictor can use a smaller dim (lightweight)
    num_patches = 16      # total patches
    mask_ratio = 0.75
    num_visible = int(num_patches * (1 - mask_ratio))
    num_masked = num_patches - num_visible
    batch_size = 2
    pred_depth = 6

    print(f"  Encoder dim:    {embed_dim}")
    print(f"  Predictor dim:  {pred_embed_dim}")
    print(f"  Total patches:  {num_patches}")
    print(f"  Visible:        {num_visible}")
    print(f"  Masked:         {num_masked}")
    print(f"  Pred depth:     {pred_depth}")

    # --- Simulate predictor components ---

    # 1. Project context tokens from encoder dim to predictor dim
    context_proj = nn.Linear(embed_dim, pred_embed_dim)

    # 2. Learnable mask tokens (one per masked position)
    mask_token = nn.Parameter(torch.zeros(1, 1, pred_embed_dim))
    nn.init.trunc_normal_(mask_token, std=0.02)

    # 3. Positional embeddings for predictor (re-use or separate)
    pred_pos_embed = nn.Parameter(torch.zeros(1, num_patches, pred_embed_dim))
    nn.init.trunc_normal_(pred_pos_embed, std=0.02)

    # 4. Transformer blocks for predictor
    pred_layer = nn.TransformerEncoderLayer(
        d_model=pred_embed_dim, nhead=6,
        dim_feedforward=int(pred_embed_dim * 4),
        dropout=0.0, activation="gelu",
        batch_first=True, norm_first=True,
    )
    pred_blocks = nn.TransformerEncoder(pred_layer, num_layers=pred_depth)

    # 5. Output projection back to encoder dim
    output_proj = nn.Linear(pred_embed_dim, embed_dim)

    # --- Forward pass ---
    # Simulate context embeddings from encoder
    context_embeddings = torch.randn(batch_size, num_visible, embed_dim)
    print(f"\n  Context input:  {context_embeddings.shape}")

    # Project to predictor dim
    context_tokens = context_proj(context_embeddings)
    print(f"  After proj:     {context_tokens.shape}")

    # Create mask tokens for masked positions
    mask_tokens = mask_token.expand(batch_size, num_masked, -1)
    print(f"  Mask tokens:    {mask_tokens.shape}")

    # Combine: [visible_tokens, mask_tokens] (or interleave at correct positions)
    # Simple concatenation for shape test:
    full_sequence = torch.cat([context_tokens, mask_tokens], dim=1)
    print(f"  Full sequence:  {full_sequence.shape}")
    assert full_sequence.shape == (batch_size, num_patches, pred_embed_dim)

    # Add positional encoding
    full_sequence = full_sequence + pred_pos_embed

    # Pass through predictor transformer
    pred_out = pred_blocks(full_sequence)
    print(f"  Pred output:    {pred_out.shape}")
    assert pred_out.shape == (batch_size, num_patches, pred_embed_dim)

    # Extract only the masked position predictions
    masked_predictions = pred_out[:, num_visible:, :]  # Last num_masked tokens
    print(f"  Masked preds:   {masked_predictions.shape}")
    assert masked_predictions.shape == (batch_size, num_masked, pred_embed_dim)

    # Project back to encoder dim for loss computation
    predictions = output_proj(masked_predictions)
    print(f"  Final output:   {predictions.shape}")
    assert predictions.shape == (batch_size, num_masked, embed_dim)

    print(f"\n  ✅ PASSED — Predictor shapes are correct")


def test_predictor_gradient():
    """Test that gradients flow through the predictor."""
    print("\n" + "=" * 60)
    print("TEST: Predictor — Gradient Flow")
    print("=" * 60)

    embed_dim = 384
    pred_embed_dim = 192
    num_visible = 4
    num_masked = 12
    batch_size = 2

    # Simple predictor
    predictor = nn.Sequential(
        nn.Linear(embed_dim, pred_embed_dim),
        nn.GELU(),
        nn.Linear(pred_embed_dim, embed_dim),
    )

    context = torch.randn(batch_size, num_visible, embed_dim, requires_grad=True)
    # Simple test: predict from context mean
    context_summary = context.mean(dim=1, keepdim=True).expand(-1, num_masked, -1)
    pred = predictor(context_summary)

    loss = pred.sum()
    loss.backward()

    assert context.grad is not None, "FAIL: no gradient on context"
    print(f"  Context grad shape:  {context.grad.shape}")
    print(f"  ✅ PASSED — Gradients flow through predictor")


if __name__ == "__main__":
    test_predictor_concept()
    test_predictor_gradient()
    print("\n" + "=" * 60)
    print("ALL PREDICTOR TESTS PASSED ✅")
    print("=" * 60)
