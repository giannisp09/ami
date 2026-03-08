"""
V-JEPA Visualization Suite
============================

Comprehensive visualizations for the V-JEPA video encoder,
integrating with your existing interpretability tools.

Produces:
    1. Input video frames gallery
    2. Patch embedding heatmaps (what the 3D conv sees)
    3. Positional embedding similarity matrix
    4. Token-space PCA/t-SNE (2D projection of encoder tokens)
    5. Activation flow across transformer layers
    6. Per-layer activation distributions (histograms)
    7. Layer health check report
    8. Shape trace log (using your ShapeTracer)
    9. Attention pattern visualization

Usage:
    # From the project root:
    python -m ami.interpretabilty.vjepa_viz

    # Or via Makefile:
    make viz-vjepa

All outputs are saved to  outputs/vjepa_viz/<timestamp>/
"""

from __future__ import annotations

import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Our interpretability tools ───────────────────────────────────────
from ami.interpretabilty.activation_maps import ActivationInspector
from ami.interpretabilty.shape_tracer import (
    ShapeChangeTracer,
    register_hooks,
    remove_hooks,
    trace_forward,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ═════════════════════════════════════════════════════════════════════
#  Output directory management
# ═════════════════════════════════════════════════════════════════════

def _make_output_dir(base: str = "outputs/vjepa_viz") -> Path:
    """Create a timestamped output directory."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(base) / ts
    out.mkdir(parents=True, exist_ok=True)
    return out


# ═════════════════════════════════════════════════════════════════════
#  1. Input Video Frames
# ═════════════════════════════════════════════════════════════════════

def viz_input_frames(
    video: torch.Tensor,
    out_dir: Path,
    max_frames: int = 10,
    filename: str = "01_input_frames.png",
):
    """
    Show the raw input video frames side by side.

    Args:
        video: [T, C, H, W] single video (no batch dim).
    """
    if not HAS_MPL:
        return
    T = min(video.shape[0], max_frames)
    fig, axes = plt.subplots(1, T, figsize=(2.5 * T, 3))
    fig.suptitle("Input Video Frames", fontsize=14, fontweight="bold", y=1.02)

    if T == 1:
        axes = [axes]

    for t in range(T):
        ax = axes[t]
        frame = video[t]  # [C, H, W]
        if frame.shape[0] == 1:
            ax.imshow(frame[0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(frame.permute(1, 2, 0).cpu().numpy())
        ax.set_title(f"t={t}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  2. Patch Embedding Visualization
# ═════════════════════════════════════════════════════════════════════

def viz_patch_embeddings(
    inspector: ActivationInspector,
    out_dir: Path,
    filename: str = "02_patch_embeddings.png",
):
    """
    Visualize the output of the 3D Conv patch embedding layer.
    Shows the mean activation across embed dimensions as a spatial heatmap
    for each temporal slice.
    """
    if not HAS_MPL:
        return

    # Find the patch_embed.proj layer
    patch_layer = None
    for name in inspector.layer_names():
        if "patch_embed" in name and "proj" in name:
            patch_layer = name
            break

    if patch_layer is None:
        # Try the full patch_embed
        for name in inspector.layer_names():
            if "patch_embed" in name:
                patch_layer = name
                break

    if patch_layer is None:
        print("  ⚠ Patch embedding layer not found, skipping")
        return

    tensor = inspector.get_activation(patch_layer)
    if tensor is None:
        return

    # tensor is [B, SeqLen, Dim] after flatten+transpose
    # Or [B, Dim, T', H', W'] before flatten
    sample = tensor[0]  # first batch

    if sample.dim() == 2:
        # [SeqLen, Dim] — compute mean activation per token
        seq_len = sample.shape[0]
        mean_act = sample.float().mean(dim=-1)  # [SeqLen]

        # Try to reshape to spatial grid
        grid_size = int(math.sqrt(seq_len))
        if grid_size * grid_size == seq_len:
            grid = mean_act.reshape(grid_size, grid_size)
            fig, ax = plt.subplots(1, 1, figsize=(5, 4))
            fig.suptitle(f"Patch Embeddings: Mean Activation\n({patch_layer})",
                         fontsize=12, fontweight="bold")
            im = ax.imshow(grid.numpy(), cmap="magma", aspect="auto")
            ax.set_xlabel("Spatial W")
            ax.set_ylabel("Spatial H")
            plt.colorbar(im, ax=ax, fraction=0.046)
        else:
            # Might be T' * H' * W', show as 1D bar
            fig, ax = plt.subplots(1, 1, figsize=(12, 3))
            fig.suptitle(f"Patch Embeddings: Mean Activation per Token\n({patch_layer})",
                         fontsize=12, fontweight="bold")
            ax.bar(range(seq_len), mean_act.numpy(), color="#E94560", edgecolor="none",
                   width=1.0)
            ax.set_xlabel("Token Index (spatial-temporal)")
            ax.set_ylabel("Mean Activation")
            ax.grid(axis="y", alpha=0.3)

    elif sample.dim() == 3:
        # [Dim, T', H'xW'] or similar — take mean over dim 0
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        mean_map = sample.float().mean(dim=0)  # collapse first dim
        im = ax.imshow(mean_map.numpy(), cmap="magma", aspect="auto")
        fig.suptitle(f"Patch Embeddings: Spatial-Temporal Heatmap\n({patch_layer})",
                     fontsize=12, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046)
    else:
        print(f"  ⚠ Unexpected patch embed shape: {list(sample.shape)}")
        return

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  3. Positional Embedding Similarity
# ═════════════════════════════════════════════════════════════════════

def viz_positional_embeddings(
    model: nn.Module,
    out_dir: Path,
    filename: str = "03_pos_embed_similarity.png",
):
    """
    Visualize the learned positional embeddings as a cosine similarity matrix.
    Reveals what positions the model considers "related".
    """
    if not HAS_MPL:
        return

    pos_embed = None
    for name, param in model.named_parameters():
        if "pos_embed" in name:
            pos_embed = param.detach().cpu().float()
            break

    if pos_embed is None:
        print("  ⚠ No positional embedding found, skipping")
        return

    # pos_embed: [1, N, D]
    pe = pos_embed.squeeze(0)  # [N, D]
    pe_norm = F.normalize(pe, dim=-1)
    sim = (pe_norm @ pe_norm.T).numpy()  # [N, N]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Positional Embeddings Analysis", fontsize=14, fontweight="bold")

    # Cosine similarity
    ax = axes[0]
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_title("Cosine Similarity", fontsize=10)
    ax.set_xlabel("Position j")
    ax.set_ylabel("Position i")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # L2 distance
    ax = axes[1]
    dist = torch.cdist(pe.unsqueeze(0), pe.unsqueeze(0)).squeeze(0).numpy()
    im = ax.imshow(dist, cmap="viridis", aspect="auto")
    ax.set_title("L2 Distance", fontsize=10)
    ax.set_xlabel("Position j")
    ax.set_ylabel("Position i")
    plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  4. Token-Space PCA
# ═════════════════════════════════════════════════════════════════════

def viz_token_pca(
    inspector: ActivationInspector,
    out_dir: Path,
    filename: str = "04_token_pca.png",
):
    """
    Project encoder output tokens into 2D with PCA.
    Color-coded by token position to see spatial/temporal structure.
    """
    if not HAS_MPL or not HAS_SKLEARN:
        if not HAS_SKLEARN:
            print("  ⚠ scikit-learn required for PCA, skipping (pip install scikit-learn)")
        return

    # Get the final output (after norm layer)
    norm_layer = None
    for name in reversed(inspector.layer_names()):
        if "norm" in name.lower():
            norm_layer = name
            break

    if norm_layer is None:
        # Fall back to last layer
        norm_layer = inspector.layer_names()[-1] if inspector.layer_names() else None

    if norm_layer is None:
        print("  ⚠ No output layer found, skipping PCA")
        return

    tensor = inspector.get_activation(norm_layer)
    if tensor is None or tensor.dim() < 2:
        return

    # [B, SeqLen, Dim]
    tokens = tensor[0].float().numpy()  # first batch
    n_tokens = tokens.shape[0]

    pca = PCA(n_components=2)
    projected = pca.fit_transform(tokens)  # [N, 2]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Token Space PCA — {norm_layer}\n"
                 f"Explained variance: {pca.explained_variance_ratio_.sum():.1%}",
                 fontsize=12, fontweight="bold")

    # Color by position index
    ax = axes[0]
    scatter = ax.scatter(
        projected[:, 0], projected[:, 1],
        c=range(n_tokens), cmap="viridis", s=20, alpha=0.8, edgecolors="white",
        linewidths=0.3
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Colored by Token Position", fontsize=10)
    plt.colorbar(scatter, ax=ax, label="Token index")
    ax.grid(alpha=0.2)

    # Color by L2 norm of each token
    ax = axes[1]
    norms = torch.tensor(tokens).norm(dim=-1).numpy()
    scatter = ax.scatter(
        projected[:, 0], projected[:, 1],
        c=norms, cmap="plasma", s=20, alpha=0.8, edgecolors="white",
        linewidths=0.3
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Colored by Token L2 Norm", fontsize=10)
    plt.colorbar(scatter, ax=ax, label="L2 norm")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  5. Activation Flow Across Layers
# ═════════════════════════════════════════════════════════════════════

def viz_activation_flow(
    inspector: ActivationInspector,
    out_dir: Path,
    filename: str = "05_activation_flow.png",
):
    """
    Track how activation statistics evolve through the model.
    Shows mean, std, max, and sparsity for each layer.
    """
    if not HAS_MPL:
        return

    names = []
    means = []
    stds = []
    maxs = []
    sparsities = []

    for name, info in inspector.activations.items():
        tensor = list(info["tensors"].values())[0].float()
        names.append(f"{name}\n({info['class']})")
        means.append(tensor.mean().item())
        stds.append(tensor.std().item() if tensor.numel() > 1 else 0)
        maxs.append(tensor.abs().max().item())
        sparsities.append((tensor == 0).float().mean().item() * 100)

    x = range(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(max(14, len(names) * 0.6), 10))
    fig.suptitle("Activation Flow Through V-JEPA", fontsize=14, fontweight="bold")

    # Mean
    ax = axes[0, 0]
    ax.bar(x, means, color="#3498DB", edgecolor="none", alpha=0.8)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_ylabel("Mean")
    ax.set_title("Mean Activation", fontsize=11)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
    ax.grid(axis="y", alpha=0.3)

    # Std
    ax = axes[0, 1]
    ax.bar(x, stds, color="#E74C3C", edgecolor="none", alpha=0.8)
    ax.set_ylabel("Std")
    ax.set_title("Activation Std (spread)", fontsize=11)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
    ax.grid(axis="y", alpha=0.3)

    # Max absolute
    ax = axes[1, 0]
    ax.bar(x, maxs, color="#2ECC71", edgecolor="none", alpha=0.8)
    ax.set_ylabel("|max|")
    ax.set_title("Max Absolute Value", fontsize=11)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
    ax.grid(axis="y", alpha=0.3)

    # Sparsity
    ax = axes[1, 1]
    ax.bar(x, sparsities, color="#9B59B6", edgecolor="none", alpha=0.8)
    ax.set_ylabel("% Zeros")
    ax.set_title("Sparsity (% zero activations)", fontsize=11)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  6. Token Norms Over Sequence (spatial-temporal)
# ═════════════════════════════════════════════════════════════════════

def viz_token_norms(
    inspector: ActivationInspector,
    out_dir: Path,
    filename: str = "06_token_norms.png",
):
    """
    Show the L2 norm of each token in the final output.
    Reveals which spatial-temporal positions carry the most information.
    """
    if not HAS_MPL:
        return

    # Find norm layer
    norm_layer = None
    for name in reversed(inspector.layer_names()):
        if "norm" in name.lower():
            norm_layer = name
            break

    if norm_layer is None:
        norm_layer = inspector.layer_names()[-1] if inspector.layer_names() else None

    if norm_layer is None:
        return

    tensor = inspector.get_activation(norm_layer)
    if tensor is None or tensor.dim() < 2:
        return

    # [B, SeqLen, Dim]
    tokens = tensor[0].float()  # first batch
    norms = tokens.norm(dim=-1)  # [SeqLen]
    n = norms.shape[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f"Token Norms — {norm_layer}", fontsize=12, fontweight="bold")

    # Bar chart
    ax = axes[0]
    colors = cm.viridis(Normalize()(norms.numpy()))
    ax.bar(range(n), norms.numpy(), color=colors, edgecolor="none", width=1.0)
    ax.set_xlabel("Token Index (spatiotemporal)")
    ax.set_ylabel("L2 Norm")
    ax.set_title("Per-Token L2 Norm", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Try spatial grid
    ax = axes[1]
    grid_size = int(math.sqrt(n))
    if grid_size * grid_size == n:
        grid = norms.reshape(grid_size, grid_size).numpy()
        im = ax.imshow(grid, cmap="hot", aspect="auto")
        ax.set_title(f"Spatial Norm Map ({grid_size}×{grid_size})", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046)
    else:
        # Show as line
        ax.plot(range(n), norms.numpy(), color="#E94560", linewidth=1.5)
        ax.fill_between(range(n), norms.numpy(), alpha=0.2, color="#E94560")
        ax.set_xlabel("Token Index")
        ax.set_ylabel("L2 Norm")
        ax.set_title("Token Norm Trend", fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  7. Token Similarity Matrix
# ═════════════════════════════════════════════════════════════════════

def viz_token_similarity(
    inspector: ActivationInspector,
    out_dir: Path,
    filename: str = "07_token_similarity.png",
):
    """
    Cosine similarity between all output tokens.
    Shows which spatiotemporal positions produce similar representations.
    """
    if not HAS_MPL:
        return

    norm_layer = None
    for name in reversed(inspector.layer_names()):
        if "norm" in name.lower():
            norm_layer = name
            break

    if norm_layer is None:
        norm_layer = inspector.layer_names()[-1] if inspector.layer_names() else None

    if norm_layer is None:
        return

    tensor = inspector.get_activation(norm_layer)
    if tensor is None or tensor.dim() < 2:
        return

    tokens = tensor[0].float()  # [SeqLen, Dim]
    tokens_norm = F.normalize(tokens, dim=-1)
    sim = (tokens_norm @ tokens_norm.T).numpy()

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    fig.suptitle(f"Token Cosine Similarity\n{norm_layer}",
                 fontsize=12, fontweight="bold")
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xlabel("Token j")
    ax.set_ylabel("Token i")
    plt.colorbar(im, ax=ax, fraction=0.046, label="Cosine Sim")
    plt.tight_layout()
    path = out_dir / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  8. Summary Report (text)
# ═════════════════════════════════════════════════════════════════════

def write_summary_report(
    inspector: ActivationInspector,
    model: nn.Module,
    video_shape: Tuple,
    output_shape: Tuple,
    out_dir: Path,
    filename: str = "00_summary_report.txt",
):
    """Write a text summary of the model and captured activations."""
    lines = []
    lines.append("=" * 80)
    lines.append("  V-JEPA Visualization Report")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"  Input shape:  {list(video_shape)}")
    lines.append(f"  Output shape: {list(output_shape)}")
    lines.append(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")
    lines.append(f"  Layers captured: {len(inspector.activations)}")
    lines.append("")

    # Per-layer summary
    lines.append("  Layer Summary:")
    lines.append("  " + "-" * 76)
    lines.append(f"  {'Layer':<40} {'Class':<20} {'Output Shape':<20}")
    lines.append("  " + "-" * 76)

    for name, info in inspector.activations.items():
        cls = info["class"]
        shape = str(info["output_shape"])
        lines.append(f"  {name:<40} {cls:<20} {shape:<20}")

    lines.append("  " + "-" * 76)
    lines.append("")

    # Health check
    issues_found = False
    for name, info in inspector.activations.items():
        for label, tensor in info["tensors"].items():
            t = tensor.float()
            n_nan = torch.isnan(t).sum().item()
            n_inf = torch.isinf(t).sum().item()
            std = t.std().item() if t.numel() > 1 else 0
            mx = t.abs().max().item()

            flags = []
            if n_nan > 0: flags.append(f"NaN({n_nan})")
            if n_inf > 0: flags.append(f"Inf({n_inf})")
            if std < 1e-6 and t.numel() > 1: flags.append("DEAD")
            if mx > 100: flags.append(f"EXPLODING(max={mx:.0f})")

            if flags:
                if not issues_found:
                    lines.append("  ⚠ Health Issues:")
                    issues_found = True
                lines.append(f"    {name}: {', '.join(flags)}")

    if not issues_found:
        lines.append("  ✅ Health Check: All layers look healthy!")

    lines.append("")
    lines.append("=" * 80)

    report = "\n".join(lines)
    path = out_dir / filename
    path.write_text(report)
    print(report)
    print(f"\n  💾 {filename}")


# ═════════════════════════════════════════════════════════════════════
#  MAIN — Run everything
# ═════════════════════════════════════════════════════════════════════

def run_vjepa_viz(
    use_dataset: bool = False,
    img_size: int = 64,
    num_frames: int = 10,
    in_chans: int = 1,
    depth: int = 12,
    num_heads: int = 12,
    embed_dim: int = 768,
    output_base: str = "outputs/vjepa_viz",
):
    """
    Run the full V-JEPA visualization pipeline.

    Args:
        use_dataset: If True, load a real MovingMNIST sample. Otherwise synthetic.
    """
    from ami.models.v_jepa.visual_encoder import VJEPAEncoder

    print()
    print("╔" + "═" * 68 + "╗")
    print("║   V-JEPA Visualization Suite                                      ║")
    print("╚" + "═" * 68 + "╝")
    print()

    # ── Output directory ─────────────────────────────────────────────
    out_dir = _make_output_dir(output_base)
    print(f"  📁 Output directory: {out_dir}")
    print()

    # ── Build model ──────────────────────────────────────────────────
    print("  🏗  Building V-JEPA encoder...")
    encoder = VJEPAEncoder(
        img_size=img_size,
        num_frames=num_frames,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
    )
    encoder.eval()
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"     Parameters: {total_params:,}")
    print()

    # ── Prepare input ────────────────────────────────────────────────
    if use_dataset:
        print("  📦 Loading MovingMNIST sample...")
        try:
            from ami.data.dataset import MovingMNISTDataset
            dataset = MovingMNISTDataset(
                root="./data", split="train",
                sequence_length=num_frames, img_size=img_size
            )
            video = dataset[0]  # [T, C, H, W]
            print(f"     Loaded sample shape: {list(video.shape)}")
        except Exception as e:
            print(f"     ⚠ Dataset load failed: {e}")
            print("     Using synthetic data instead.")
            video = torch.randn(num_frames, in_chans, img_size, img_size).clamp(0, 1)
    else:
        print("  🎲 Generating synthetic video input...")
        video = torch.randn(num_frames, in_chans, img_size, img_size).clamp(0, 1)
        print(f"     Shape: {list(video.shape)}")

    batch_video = video.unsqueeze(0)  # [1, T, C, H, W]
    print()

    # ── Step 1: Shape trace ──────────────────────────────────────────
    print("  ━━━ Step 1: Shape Trace ━━━")
    with ShapeChangeTracer(encoder, stats=True) as tracer:
        with torch.no_grad():
            output = encoder(batch_video)
    print(f"  Output shape: {list(output.shape)}")
    print()

    # ── Step 2: Activation capture ───────────────────────────────────
    print("  ━━━ Step 2: Activation Capture ━━━")
    inspector = ActivationInspector(encoder)
    output = inspector.capture(batch_video)
    print(f"  Captured {len(inspector.activations)} layers")
    print()

    # ── Step 3: Health check ─────────────────────────────────────────
    print("  ━━━ Step 3: Health Check ━━━")
    inspector.health_check()

    # ── Step 4: Generate all visualizations ──────────────────────────
    print("  ━━━ Step 4: Generating Visualizations ━━━")

    # 4.0 Summary report
    write_summary_report(inspector, encoder, batch_video.shape, output.shape, out_dir)

    # 4.1 Input frames
    viz_input_frames(video, out_dir)

    # 4.2 Patch embeddings
    viz_patch_embeddings(inspector, out_dir)

    # 4.3 Positional embeddings
    viz_positional_embeddings(encoder, out_dir)

    # 4.4 Token PCA
    viz_token_pca(inspector, out_dir)

    # 4.5 Activation flow
    viz_activation_flow(inspector, out_dir)

    # 4.6 Token norms
    viz_token_norms(inspector, out_dir)

    # 4.7 Token similarity
    viz_token_similarity(inspector, out_dir)

    # 4.8 Histograms (using ActivationInspector)
    if HAS_MPL:
        path = str(out_dir / "08_activation_histograms.png")
        inspector.histogram(save_path=path)

    # 4.9 Layer comparison (using ActivationInspector)
    if HAS_MPL:
        for metric in ["std", "mean"]:
            path = str(out_dir / f"09_layer_{metric}_comparison.png")
            inspector.compare_layers(metric=metric, save_path=path)

    print()
    print("  ━━━ Step 5: Token Inspector (CLS + last) ━━━")
    # Show tokens from the final norm layer
    for name in reversed(inspector.layer_names()):
        if "norm" in name.lower():
            inspector.token_inspector(name, token_indices=[0, 1, -1], max_dims=8)
            break

    # ── Done ─────────────────────────────────────────────────────────
    print()
    print("╔" + "═" * 68 + "╗")
    print(f"║  ✅ All visualizations saved to:                                  ║")
    print(f"║     {str(out_dir):<63}║")
    print("╚" + "═" * 68 + "╝")
    print()

    return out_dir


# ═════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="V-JEPA Visualization Suite")
    parser.add_argument("--dataset", action="store_true",
                        help="Use real MovingMNIST data instead of synthetic")
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--depth", type=int, default=4,
                        help="Transformer depth (default 4 for quick testing)")
    parser.add_argument("--embed-dim", type=int, default=384,
                        help="Embedding dimension (default 384 for quick testing)")
    parser.add_argument("--num-heads", type=int, default=6)
    args = parser.parse_args()

    run_vjepa_viz(
        use_dataset=args.dataset,
        img_size=args.img_size,
        num_frames=args.num_frames,
        depth=args.depth,
        num_heads=args.num_heads,
        embed_dim=args.embed_dim,
    )
