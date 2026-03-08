"""
Test: Transformer Encoder Block
================================
Verifies that:
  1. A single TransformerEncoderLayer preserves shape [B, seq_len, embed_dim]
  2. Stacked TransformerEncoder (multiple layers) preserves shape
  3. Attention is working (output differs from input)
  4. Gradient flow works through the blocks

Run:  python -m tests.test_transformer_block
"""

import torch
import torch.nn as nn


def test_single_block():
    print("=" * 60)
    print("TEST: Single Transformer Encoder Block")
    print("=" * 60)

    configs = [
        {"embed_dim": 768, "nhead": 12, "mlp_ratio": 4.0, "seq_len": 16, "batch_size": 2},
        {"embed_dim": 384, "nhead": 6,  "mlp_ratio": 4.0, "seq_len": 64, "batch_size": 4},
    ]

    for i, cfg in enumerate(configs):
        print(f"\n--- Config {i+1}: dim={cfg['embed_dim']}, heads={cfg['nhead']}, "
              f"seq={cfg['seq_len']}, batch={cfg['batch_size']} ---")

        block = nn.TransformerEncoderLayer(
            d_model=cfg["embed_dim"],
            nhead=cfg["nhead"],
            dim_feedforward=int(cfg["embed_dim"] * cfg["mlp_ratio"]),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm (modern ViT standard)
        )

        x = torch.randn(cfg["batch_size"], cfg["seq_len"], cfg["embed_dim"])
        print(f"  Input shape:  {x.shape}")

        out = block(x)
        print(f"  Output shape: {out.shape}")

        assert out.shape == x.shape, f"FAIL: shape mismatch {out.shape} != {x.shape}"
        assert not torch.allclose(x, out, atol=1e-5), "FAIL: output should differ from input"

        print(f"  ✅ PASSED")


def test_stacked_blocks():
    print("\n" + "=" * 60)
    print("TEST: Stacked Transformer Encoder (multiple layers)")
    print("=" * 60)

    embed_dim = 768
    nhead = 12
    depth = 12
    seq_len = 16
    batch_size = 2

    print(f"\n  depth={depth}, dim={embed_dim}, heads={nhead}, seq={seq_len}")

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=nhead,
        dim_feedforward=int(embed_dim * 4.0),
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    x = torch.randn(batch_size, seq_len, embed_dim)
    print(f"  Input shape:  {x.shape}")

    out = blocks(x)
    print(f"  Output shape: {out.shape}")

    assert out.shape == x.shape, f"FAIL: shape mismatch"

    # Count parameters
    num_params = sum(p.numel() for p in blocks.parameters())
    print(f"  Parameters:   {num_params:,} ({num_params / 1e6:.1f}M)")

    print(f"  ✅ PASSED")


def test_gradient_flow():
    print("\n" + "=" * 60)
    print("TEST: Gradient Flow Through Transformer")
    print("=" * 60)

    embed_dim = 384
    nhead = 6
    depth = 4

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=nhead,
        dim_feedforward=int(embed_dim * 4.0),
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    x = torch.randn(2, 16, embed_dim, requires_grad=True)
    out = blocks(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "FAIL: no gradient on input"
    assert x.grad.shape == x.shape, "FAIL: gradient shape mismatch"
    assert not torch.all(x.grad == 0), "FAIL: gradients are all zero"

    print(f"  Input grad shape: {x.grad.shape}")
    print(f"  Grad mean:        {x.grad.mean().item():.6f}")
    print(f"  Grad std:         {x.grad.std().item():.6f}")
    print(f"  ✅ PASSED — Gradients flow correctly")


if __name__ == "__main__":
    test_single_block()
    test_stacked_blocks()
    test_gradient_flow()
    print("\n" + "=" * 60)
    print("ALL TRANSFORMER BLOCK TESTS PASSED ✅")
    print("=" * 60)
