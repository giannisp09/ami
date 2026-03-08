"""
Activation Inspector — See What Your Model Is Thinking
========================================================

Captures, stores, and visualizes the *actual values* flowing through
your VL_JEPA model (or any PyTorch model), not just shapes.

Features:
    ActivationInspector  — hook-based capture + rich terminal stats
    .summary()           — per-layer distribution: mean, std, percentiles, sparsity
    .histogram()         — matplotlib histograms of activation distributions
    .heatmap()           — spatial heatmaps for conv / patch layers
    .attention_map()     — attention weight visualization
    .health_check()      — flag dead neurons, exploding/vanishing values
    .compare_layers()    — side-by-side bar chart of layer statistics
    .token_inspector()   — show actual token values for specific positions

Usage:
    from ami.interpretabilty.activation_maps import ActivationInspector

    inspector = ActivationInspector(model)
    inspector.capture(dummy_input)
    inspector.summary()
    inspector.histogram()
    inspector.health_check()
    inspector.clear()
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _first_tensor(x: Any) -> Optional[torch.Tensor]:
    """Return the first tensor found in a nested structure."""
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for item in x:
            t = _first_tensor(item)
            if t is not None:
                return t
    if isinstance(x, dict):
        for v in x.values():
            t = _first_tensor(v)
            if t is not None:
                return t
    return None


def _all_tensors(x: Any) -> List[Tuple[str, torch.Tensor]]:
    """Return all tensors found in a nested structure with labels."""
    results = []
    if isinstance(x, torch.Tensor):
        results.append(("output", x))
    elif isinstance(x, (tuple, list)):
        for i, item in enumerate(x):
            if isinstance(item, torch.Tensor):
                results.append((f"output[{i}]", item))
    elif isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, torch.Tensor):
                results.append((str(k), v))
    return results


def _matches_filter(
    module: nn.Module,
    name: str,
    include: Optional[Sequence[Union[str, Type[nn.Module]]]],
    exclude: Optional[Sequence[Union[str, Type[nn.Module]]]],
) -> bool:
    cls_name = type(module).__name__
    if exclude:
        for f in exclude:
            if isinstance(f, str) and (f in name or f == cls_name):
                return False
            elif isinstance(f, type) and isinstance(module, f):
                return False
    if include:
        for f in include:
            if isinstance(f, str) and (f in name or f == cls_name):
                return True
            elif isinstance(f, type) and isinstance(module, f):
                return True
        return False
    return True


# ─────────────────────────────────────────────────────────────────────
# ActivationInspector
# ─────────────────────────────────────────────────────────────────────

class ActivationInspector:
    """
    Captures and inspects activation values through a PyTorch model.

    Stores actual tensor values (detached, on CPU) so you can inspect,
    visualize, and diagnose what's happening inside each layer.

    Args:
        model:      The model to inspect.
        include:    Module class names / types to include (None = all).
        exclude:    Module class names / types to exclude.
        max_store:  Max number of elements to store per activation
                    (to avoid OOM on huge models). None = store all.
    """

    def __init__(
        self,
        model: nn.Module,
        include: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
        exclude: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
        max_store: Optional[int] = None,
    ):
        self.model = model
        self.include = include
        self.exclude = exclude
        self.max_store = max_store

        # OrderedDict preserving forward-pass order
        # key: module name, value: dict with 'tensor', 'class', 'input_shape', etc.
        self.activations: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._handles: list = []
        self._order: list = []

    # ── Capture ───────────────────────────────────────────────────

    def capture(self, x: torch.Tensor, **model_kwargs) -> torch.Tensor:
        """
        Run a forward pass and capture all activations.

        Args:
            x:  Input tensor.
            **model_kwargs: Extra keyword args passed to model.forward().

        Returns:
            Model output.
        """
        self.clear()
        self._attach_hooks()

        with torch.no_grad():
            out = self.model(x, **model_kwargs)

        self._remove_hooks()
        return out

    def _attach_hooks(self):
        """Attach forward hooks to collect activations."""
        for name, module in self.model.named_modules():
            if not _matches_filter(module, name, self.include, self.exclude):
                continue

            def _make_hook(mod_name: str):
                def _hook(mod, inp, out):
                    # Get all output tensors
                    all_out = _all_tensors(out)
                    first_t = _first_tensor(out)
                    first_in = _first_tensor(inp)

                    # Store (detached, CPU, possibly truncated)
                    stored_tensors = {}
                    for label, t in all_out:
                        t_cpu = t.detach().cpu()
                        if self.max_store and t_cpu.numel() > self.max_store:
                            t_cpu = t_cpu.flatten()[:self.max_store]
                        stored_tensors[label] = t_cpu

                    self.activations[mod_name] = {
                        "class": type(mod).__name__,
                        "tensors": stored_tensors,
                        "input_shape": list(first_in.shape) if first_in is not None else None,
                        "output_shape": list(first_t.shape) if first_t is not None else None,
                        "dtype": str(first_t.dtype) if first_t is not None else "n/a",
                        "num_params": sum(p.numel() for p in mod.parameters(recurse=False)),
                    }
                    self._order.append(mod_name)
                return _hook

            h = module.register_forward_hook(_make_hook(name))
            self._handles.append(h)

    def _remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def clear(self):
        """Clear all stored activations."""
        self.activations.clear()
        self._order.clear()

    # ── Summary — rich terminal statistics ───────────────────────

    def summary(self, top_k: Optional[int] = None):
        """
        Print detailed statistics for all captured activations.

        Shows: shape, mean, std, min, max, percentiles (1%, 25%, 50%, 75%, 99%),
        sparsity (% zeros), L2 norm, and number of NaN/Inf values.
        """
        if not self.activations:
            print("⚠  No activations captured. Call .capture(x) first.")
            return

        entries = list(self.activations.items())
        if top_k:
            entries = entries[:top_k]

        print()
        print("=" * 120)
        print("  ACTIVATION INSPECTOR — Value Summary")
        print("=" * 120)

        for name, info in entries:
            cls = info["class"]
            for label, tensor in info["tensors"].items():
                t = tensor.float()
                shape = list(tensor.shape)

                # Core stats
                mean = t.mean().item()
                std = t.std().item() if t.numel() > 1 else 0.0
                mn = t.min().item()
                mx = t.max().item()

                # Percentiles
                p1 = t.quantile(0.01).item()
                p25 = t.quantile(0.25).item()
                p50 = t.quantile(0.50).item()
                p75 = t.quantile(0.75).item()
                p99 = t.quantile(0.99).item()

                # Sparsity & norms
                sparsity = (t == 0).float().mean().item() * 100
                l2_norm = t.norm(2).item()
                n_nan = torch.isnan(t).sum().item()
                n_inf = torch.isinf(t).sum().item()

                # Print
                print(f"\n  ┌─ {name} ({cls}) — {label}")
                print(f"  │  Shape: {shape}   dtype: {info['dtype']}   "
                      f"params: {info['num_params']:,}")
                print(f"  │  mean={mean:+.6f}   std={std:.6f}   "
                      f"min={mn:+.6f}   max={mx:+.6f}")
                print(f"  │  percentiles:  1%={p1:+.4f}  25%={p25:+.4f}  "
                      f"50%={p50:+.4f}  75%={p75:+.4f}  99%={p99:+.4f}")
                print(f"  │  sparsity: {sparsity:.1f}% zeros   "
                      f"L2 norm: {l2_norm:.4f}   "
                      f"NaN: {n_nan}   Inf: {n_inf}")

                # Flag issues
                flags = []
                if n_nan > 0:
                    flags.append("🔴 NaN detected!")
                if n_inf > 0:
                    flags.append("🔴 Inf detected!")
                if std < 1e-6:
                    flags.append("🟡 Near-constant output (dead layer?)")
                if mx > 100:
                    flags.append("🟡 Large values (potential explosion)")
                if sparsity > 90:
                    flags.append("🟡 Very sparse (>90% zeros)")
                if flags:
                    print(f"  │  ⚠ {' | '.join(flags)}")
                print(f"  └{'─' * 80}")

        print()

    # ── Token Inspector — see actual values ──────────────────────

    def token_inspector(
        self,
        layer_name: str,
        token_indices: Optional[List[int]] = None,
        max_dims: int = 10,
    ):
        """
        Print actual activation values for specific tokens in a layer.

        Useful for sequence models (transformers) to see what the
        CLS token, first patch, or last token look like numerically.

        Args:
            layer_name:    Name of the layer (as shown in summary).
            token_indices: Which sequence positions to show. None = [0, -1].
            max_dims:      How many embedding dimensions to print.
        """
        if layer_name not in self.activations:
            avail = list(self.activations.keys())
            print(f"⚠  Layer '{layer_name}' not found. Available: {avail[:5]}...")
            return

        info = self.activations[layer_name]
        tensor = list(info["tensors"].values())[0]

        if tensor.dim() < 2:
            print(f"  Flat tensor {list(tensor.shape)}, first {max_dims} values:")
            print(f"  {tensor.flatten()[:max_dims].tolist()}")
            return

        if token_indices is None:
            token_indices = [0, -1]

        print(f"\n  🔬 Token Inspector: {layer_name} ({info['class']})")
        print(f"     Shape: {list(tensor.shape)}")
        print()

        # Assume shape [B, SeqLen, Dim] or [B, Dim]
        sample = tensor[0]  # first batch element
        if sample.dim() == 1:
            # [Dim] — single output
            vals = sample[:max_dims].tolist()
            print(f"     Values (first {max_dims} dims): "
                  f"{[f'{v:+.4f}' for v in vals]}")
        else:
            # [SeqLen, Dim] — sequence
            seq_len = sample.shape[0]
            for idx in token_indices:
                actual_idx = idx if idx >= 0 else seq_len + idx
                if actual_idx < 0 or actual_idx >= seq_len:
                    continue
                token = sample[actual_idx]
                vals = token[:max_dims].tolist()
                t_mean = token.float().mean().item()
                t_std = token.float().std().item()
                t_norm = token.float().norm().item()

                label = "CLS" if actual_idx == 0 else f"token[{actual_idx}]"
                print(f"     {label}:  mean={t_mean:+.4f}  std={t_std:.4f}  "
                      f"L2={t_norm:.4f}")
                print(f"       first {max_dims} dims: "
                      f"{[f'{v:+.4f}' for v in vals]}")
                print()

    # ── Health Check ─────────────────────────────────────────────

    def health_check(self):
        """
        Scan all activations for common pathologies:
          - Dead layers  (std ≈ 0)
          - Exploding    (max > 100 or mean > 10)
          - Vanishing    (std < 0.001 and mean ≈ 0)
          - NaN / Inf
          - High sparsity (>90% zeros)
        """
        if not self.activations:
            print("⚠  No activations captured.")
            return

        issues = []
        for name, info in self.activations.items():
            for label, tensor in info["tensors"].items():
                t = tensor.float()
                mean = t.mean().item()
                std = t.std().item() if t.numel() > 1 else 0.0
                mx = t.abs().max().item()
                sparsity = (t == 0).float().mean().item() * 100
                n_nan = torch.isnan(t).sum().item()
                n_inf = torch.isinf(t).sum().item()

                layer_issues = []
                if n_nan > 0:
                    layer_issues.append(f"🔴 {n_nan} NaN values")
                if n_inf > 0:
                    layer_issues.append(f"🔴 {n_inf} Inf values")
                if std < 1e-6 and t.numel() > 1:
                    layer_issues.append(f"🟡 DEAD (std={std:.2e})")
                if mx > 100:
                    layer_issues.append(f"🟡 EXPLODING (max={mx:.1f})")
                if std < 0.001 and abs(mean) < 0.001 and t.numel() > 1:
                    layer_issues.append(f"🟡 VANISHING (mean={mean:.2e}, std={std:.2e})")
                if sparsity > 90:
                    layer_issues.append(f"🟡 SPARSE ({sparsity:.0f}% zeros)")

                if layer_issues:
                    issues.append((name, info["class"], layer_issues))

        print()
        print("=" * 80)
        print("  HEALTH CHECK")
        print("=" * 80)

        if not issues:
            print("  ✅ All layers look healthy!")
        else:
            for name, cls, layer_issues in issues:
                print(f"\n  {name} ({cls}):")
                for issue in layer_issues:
                    print(f"    {issue}")

        # Overall statistics
        all_stds = []
        for info in self.activations.values():
            for t in info["tensors"].values():
                if t.numel() > 1:
                    all_stds.append(t.float().std().item())

        if all_stds:
            print(f"\n  📊 Std range across layers: "
                  f"{min(all_stds):.6f} → {max(all_stds):.6f}  "
                  f"(ratio: {max(all_stds)/(min(all_stds)+1e-12):.1f}x)")
        print("=" * 80)
        print()

    # ── Histogram — activation distributions ─────────────────────

    def histogram(
        self,
        layer_names: Optional[List[str]] = None,
        bins: int = 50,
        save_path: Optional[str] = None,
    ):
        """
        Plot histograms of activation value distributions.

        Args:
            layer_names: Which layers to plot. None = all (max 12).
            bins:        Number of histogram bins.
            save_path:   If set, save figure to this path. Otherwise show.
        """
        self._require_matplotlib()

        if layer_names is None:
            layer_names = list(self.activations.keys())

        # Limit to 12 subplots to keep things readable
        if len(layer_names) > 12:
            # Pick evenly spaced layers
            indices = [int(i * len(layer_names) / 12) for i in range(12)]
            layer_names = [layer_names[i] for i in indices]

        n = len(layer_names)
        cols = min(3, n)
        rows = math.ceil(n / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
        fig.suptitle("Activation Value Distributions", fontsize=14, fontweight="bold")

        if n == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for idx, name in enumerate(layer_names):
            if name not in self.activations:
                continue
            ax = axes[idx]
            tensor = list(self.activations[name]["tensors"].values())[0]
            vals = tensor.float().flatten().numpy()

            ax.hist(vals, bins=bins, alpha=0.8, color="#4A90D9", edgecolor="black",
                    linewidth=0.3)
            ax.axvline(vals.mean(), color="red", linestyle="--", linewidth=1,
                       label=f"mean={vals.mean():.3f}")
            ax.set_title(f"{name}\n({self.activations[name]['class']})",
                         fontsize=8, pad=3)
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)

        # Hide unused subplots
        for idx in range(n, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  💾 Histogram saved to {save_path}")
        else:
            plt.savefig("/tmp/activation_histograms.png", dpi=150, bbox_inches="tight")
            print("  💾 Histogram saved to /tmp/activation_histograms.png")
        plt.close()

    # ── Heatmap — spatial activation patterns ────────────────────

    def heatmap(
        self,
        layer_name: str,
        channel_indices: Optional[List[int]] = None,
        batch_idx: int = 0,
        save_path: Optional[str] = None,
    ):
        """
        Visualize spatial activations as heatmaps.

        Works for layers with 4D output [B, C, H, W] (conv/patch layers)
        or 3D output [B, SeqLen, Dim] (transformer layers — reshaped to grid).

        Args:
            layer_name:      Name of the layer.
            channel_indices: Which channels to show. None = first 8.
            batch_idx:       Which batch element to visualize.
            save_path:       Save path.
        """
        self._require_matplotlib()

        if layer_name not in self.activations:
            print(f"⚠  Layer '{layer_name}' not found.")
            return

        tensor = list(self.activations[layer_name]["tensors"].values())[0]
        cls = self.activations[layer_name]["class"]

        if tensor.dim() == 4:
            # [B, C, H, W] — conv output
            act = tensor[batch_idx]  # [C, H, W]
        elif tensor.dim() == 3:
            # [B, SeqLen, Dim] — try to reshape to spatial grid
            act = tensor[batch_idx]  # [SeqLen, Dim]
            seq_len = act.shape[0]
            grid_size = int(math.sqrt(seq_len))
            if grid_size * grid_size == seq_len:
                # Reshape to [Dim, grid, grid] — treat each dim as a "channel"
                act = act.T.reshape(-1, grid_size, grid_size)  # [Dim, H, W]
            elif (seq_len - 1) > 0:
                # Might have CLS token — skip it
                act_no_cls = act[1:]
                s = act_no_cls.shape[0]
                gs = int(math.sqrt(s))
                if gs * gs == s:
                    act = act_no_cls.T.reshape(-1, gs, gs)
                else:
                    print(f"⚠  Can't reshape {list(act.shape)} to spatial grid")
                    return
            else:
                print(f"⚠  Can't reshape {list(act.shape)} to spatial grid")
                return
        else:
            print(f"⚠  Layer output is {tensor.dim()}D — need 3D or 4D for heatmap")
            return

        if channel_indices is None:
            channel_indices = list(range(min(8, act.shape[0])))

        n = len(channel_indices)
        cols = min(4, n)
        rows = math.ceil(n / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3 * rows))
        fig.suptitle(f"Spatial Activations: {layer_name} ({cls})",
                     fontsize=12, fontweight="bold")

        if n == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for idx, ch in enumerate(channel_indices):
            ax = axes[idx]
            h = act[ch].float().numpy()
            im = ax.imshow(h, cmap="viridis", aspect="auto")
            ax.set_title(f"ch {ch}", fontsize=9)
            ax.tick_params(labelsize=7)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for idx in range(n, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        path = save_path or "/tmp/activation_heatmap.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  💾 Heatmap saved to {path}")
        plt.close()

    # ── Attention Map ────────────────────────────────────────────

    def attention_map(
        self,
        layer_name: Optional[str] = None,
        head_indices: Optional[List[int]] = None,
        batch_idx: int = 0,
        save_path: Optional[str] = None,
    ):
        """
        Visualize attention weight matrices.

        Looks for MultiheadAttention layers that stored attention weights
        (output[1] is the attention tensor [B, NumHeads, SeqLen, SeqLen]
        or [B, SeqLen, SeqLen]).

        Args:
            layer_name:   Specific attention layer. None = first one found.
            head_indices: Which heads to show. None = first 4.
            batch_idx:    Which batch element.
            save_path:    Save path.
        """
        self._require_matplotlib()

        # Find attention layers
        attn_layers = {}
        for name, info in self.activations.items():
            if "MultiheadAttention" in info["class"] or "Attention" in info["class"]:
                # Check if there's an attention weight tensor (output[1])
                if "output[1]" in info["tensors"]:
                    attn_layers[name] = info["tensors"]["output[1]"]

        if not attn_layers:
            print("⚠  No attention weights found. Make sure the attention "
                  "module returns (output, attention_weights).")
            print("    For nn.MultiheadAttention, set need_weights=True.")
            return

        if layer_name is None:
            layer_name = next(iter(attn_layers))
        elif layer_name not in attn_layers:
            print(f"⚠  '{layer_name}' not found. Available: {list(attn_layers.keys())}")
            return

        attn = attn_layers[layer_name].float()
        print(f"  Attention weights shape: {list(attn.shape)}")

        # Handle different shapes
        if attn.dim() == 4:
            # [B, Heads, SeqLen, SeqLen]
            attn_sample = attn[batch_idx]  # [Heads, S, S]
        elif attn.dim() == 3:
            # [B, SeqLen, SeqLen] — averaged over heads
            attn_sample = attn[batch_idx].unsqueeze(0)  # [1, S, S]
        else:
            print(f"⚠  Unexpected attention shape: {list(attn.shape)}")
            return

        n_heads = attn_sample.shape[0]
        if head_indices is None:
            head_indices = list(range(min(4, n_heads)))

        n = len(head_indices)
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))
        fig.suptitle(f"Attention Weights: {layer_name}", fontsize=12, fontweight="bold")

        if n == 1:
            axes = [axes]

        for idx, h in enumerate(head_indices):
            ax = axes[idx]
            w = attn_sample[h].numpy()
            im = ax.imshow(w, cmap="Blues", vmin=0, aspect="auto")
            label = f"Head {h}" if n_heads > 1 else "Averaged"
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("Key position", fontsize=8)
            ax.set_ylabel("Query position", fontsize=8)
            ax.tick_params(labelsize=7)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        path = save_path or "/tmp/attention_map.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  💾 Attention map saved to {path}")
        plt.close()

    # ── Compare Layers — side-by-side ────────────────────────────

    def compare_layers(
        self,
        metric: str = "std",
        save_path: Optional[str] = None,
    ):
        """
        Bar chart comparing a metric across all layers.

        Args:
            metric: 'mean', 'std', 'max', 'min', 'l2_norm', 'sparsity'
            save_path: Save path.
        """
        self._require_matplotlib()

        names = []
        values = []

        for name, info in self.activations.items():
            tensor = list(info["tensors"].values())[0].float()
            if metric == "mean":
                v = tensor.mean().item()
            elif metric == "std":
                v = tensor.std().item() if tensor.numel() > 1 else 0.0
            elif metric == "max":
                v = tensor.abs().max().item()
            elif metric == "min":
                v = tensor.abs().min().item()
            elif metric == "l2_norm":
                v = tensor.norm(2).item()
            elif metric == "sparsity":
                v = (tensor == 0).float().mean().item() * 100
            else:
                raise ValueError(f"Unknown metric: {metric}")

            names.append(f"{name}\n({info['class']})")
            values.append(v)

        fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.5), 5))
        colors = plt.cm.viridis([i / max(len(values) - 1, 1) for i in range(len(values))])
        ax.bar(range(len(values)), values, color=colors, edgecolor="black", linewidth=0.3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=6)
        ax.set_ylabel(metric, fontsize=10)
        ax.set_title(f"Layer Comparison: {metric}", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        path = save_path or "/tmp/layer_comparison.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  💾 Layer comparison saved to {path}")
        plt.close()

    # ── Utility ──────────────────────────────────────────────────

    def get_activation(self, layer_name: str) -> Optional[torch.Tensor]:
        """Get the raw stored tensor for a specific layer."""
        if layer_name in self.activations:
            return list(self.activations[layer_name]["tensors"].values())[0]
        return None

    def layer_names(self) -> List[str]:
        """List all captured layer names."""
        return list(self.activations.keys())

    def _require_matplotlib(self):
        if not HAS_MPL:
            raise ImportError(
                "matplotlib is required for visualization. "
                "Install with: pip install matplotlib"
            )

    def __repr__(self):
        n = len(self.activations)
        return f"ActivationInspector({n} layers captured)"


# ═════════════════════════════════════════════════════════════════════
# DEMO — run:  python -m ami.interpretabilty.activation_maps
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from ami.models.vl_jepa.visual_encoder import VisionEncoder

    print("=" * 80)
    print("  Activation Inspector — Demo")
    print("=" * 80)

    # Build model & dummy input
    encoder = VisionEncoder(img_size=64, patch_size=8, in_chans=1, depth=4, num_heads=8)
    encoder.eval()

    B = 2
    dummy = torch.randn(B, 1, 64, 64)

    # ── Demo 1: Capture & Summary ─────────────────────────────────
    print("\n▶ DEMO 1: Full capture & summary")
    print("─" * 60)

    inspector = ActivationInspector(encoder)
    out = inspector.capture(dummy)
    inspector.summary()

    # ── Demo 2: Token Inspector ───────────────────────────────────
    print("\n▶ DEMO 2: Token Inspector — peek at CLS and last patch")
    print("─" * 60)

    # Find the norm layer (final output)
    inspector.token_inspector("norm", token_indices=[0, 1, -1], max_dims=8)

    # ── Demo 3: Health Check ──────────────────────────────────────
    print("\n▶ DEMO 3: Health Check")
    print("─" * 60)

    inspector.health_check()

    # ── Demo 4: Filtered capture (only key layers) ────────────────
    print("\n▶ DEMO 4: Capture only Conv2d, Linear, LayerNorm")
    print("─" * 60)

    inspector_filtered = ActivationInspector(
        encoder, include=["Conv2d", "Linear", "LayerNorm"]
    )
    out = inspector_filtered.capture(dummy)
    inspector_filtered.summary(top_k=5)

    # ── Demo 5: Visualizations ────────────────────────────────────
    if HAS_MPL:
        print("\n▶ DEMO 5: Visualizations (saving to /tmp/)")
        print("─" * 60)

        inspector.histogram(save_path="/tmp/vl_jepa_histograms.png")
        inspector.compare_layers(metric="std", save_path="/tmp/vl_jepa_std_comparison.png")
        inspector.compare_layers(metric="mean", save_path="/tmp/vl_jepa_mean_comparison.png")

        # Heatmap of the patch embed conv output
        inspector.heatmap("patch_embed.proj", save_path="/tmp/vl_jepa_patch_heatmap.png")

        # Heatmap of transformer output (reshaped to spatial grid)
        inspector.heatmap("norm", save_path="/tmp/vl_jepa_norm_heatmap.png")

        print("\n  📁 All visualizations saved to /tmp/vl_jepa_*.png")
    else:
        print("\n⚠  matplotlib not installed — skipping visual demos")

    print(f"\n  Total layers captured: {len(inspector.activations)}")
    print(f"  Layer names: {inspector.layer_names()[:5]} ...")

    print("\n" + "=" * 80)
    print("  ✅ All demos completed")
    print("=" * 80)
