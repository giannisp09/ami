"""
Shape Tracer & Data-Flow Visualization for VL_JEPA
====================================================

Drop-in debugging utilities to trace tensor shapes and data flow
through any PyTorch model. Tailored for VL_JEPA but works generically.

Features:
    - register_hooks()       → full shape/dtype/device logging for every module
    - ShapeChangeTracer      → only log when shapes change (reduces spam)
    - hook_submodule()       → hook a specific dotted-path submodule
    - remove_hooks()         → clean removal of all hooks

Usage:
    from ami.interpretabilty.shape_tracer import register_hooks, remove_hooks

    handles = register_hooks(model, stats=True)
    with torch.no_grad():
        out = model(dummy_input)
    remove_hooks(handles)

Zero external dependencies — pure PyTorch + stdlib.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Any, List, Optional, Sequence, Set, Tuple, Type, Union


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _shape_str(x: Any) -> str:
    """Recursively extract shape info from tensors, tuples, lists, dicts."""
    if isinstance(x, torch.Tensor):
        return str(list(x.shape))
    elif isinstance(x, (tuple, list)):
        inner = ", ".join(_shape_str(item) for item in x)
        bracket = "(" if isinstance(x, tuple) else "["
        close = ")" if isinstance(x, tuple) else "]"
        return f"{bracket}{inner}{close}"
    elif isinstance(x, dict):
        inner = ", ".join(f"{k}: {_shape_str(v)}" for k, v in x.items())
        return "{" + inner + "}"
    elif x is None:
        return "None"
    else:
        return type(x).__name__


def _stats_str(x: Any) -> str:
    """Compute min/max/mean for the first tensor found in the output."""
    t = _first_tensor(x)
    if t is None:
        return ""
    with torch.no_grad():
        t_float = t.detach().float()
        return (
            f"  │ min={t_float.min().item():+.4f}  "
            f"max={t_float.max().item():+.4f}  "
            f"mean={t_float.mean().item():+.4f}"
        )


def _first_tensor(x: Any) -> Optional[torch.Tensor]:
    """Return the first tensor found in a (possibly nested) structure."""
    if isinstance(x, torch.Tensor):
        return x
    elif isinstance(x, (tuple, list)):
        for item in x:
            t = _first_tensor(item)
            if t is not None:
                return t
    elif isinstance(x, dict):
        for v in x.values():
            t = _first_tensor(v)
            if t is not None:
                return t
    return None


def _dtype_device(x: Any) -> str:
    """Return dtype and device of the first tensor found."""
    t = _first_tensor(x)
    if t is None:
        return "n/a"
    return f"{t.dtype}  {t.device}"


def _matches_filter(
    module: nn.Module,
    name: str,
    include: Optional[Sequence[Union[str, Type[nn.Module]]]],
    exclude: Optional[Sequence[Union[str, Type[nn.Module]]]],
) -> bool:
    """Check if a module passes include/exclude filters."""
    cls_name = type(module).__name__

    if exclude:
        for filt in exclude:
            if isinstance(filt, str):
                if filt in name or filt == cls_name:
                    return False
            elif isinstance(filt, type) and isinstance(module, filt):
                return False

    if include:
        for filt in include:
            if isinstance(filt, str):
                if filt in name or filt == cls_name:
                    return True
            elif isinstance(filt, type) and isinstance(module, filt):
                return True
        return False  # include list specified but nothing matched

    return True  # no include list → accept all (that weren't excluded)


# ─────────────────────────────────────────────────────────────────────
# 1. register_hooks — full verbose trace
# ─────────────────────────────────────────────────────────────────────

_HEADER = (
    f"{'Module':<50} {'Class':<30} {'Input Shape':<35} "
    f"{'Output Shape':<35} {'dtype / device':<25}"
)
_SEP = "─" * 175


def register_hooks(
    model: nn.Module,
    include: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    exclude: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    verbose: bool = True,
    stats: bool = False,
) -> List[torch.utils.hooks.RemovableHook]:
    """
    Attach forward hooks to selected modules and print shape information.

    Args:
        model:   The model (or submodule) to instrument.
        include: Only hook modules whose class name or full name matches
                 one of these strings / types.  None = hook everything.
        exclude: Skip modules matching these.  Applied before include.
        verbose: If True, print the header and separator lines.
        stats:   If True, also print min/max/mean on outputs.

    Returns:
        List of hook handles — pass to remove_hooks() when done.

    Example:
        handles = register_hooks(model, include=["Conv2d", "Linear", "LayerNorm"])
        with torch.no_grad():
            out = model(x)
        remove_hooks(handles)
    """
    handles: list = []

    if verbose:
        print()
        print(_SEP)
        print(_HEADER)
        print(_SEP)

    for name, module in model.named_modules():
        if not _matches_filter(module, name, include, exclude):
            continue

        def _make_hook(mod_name: str):
            def _hook(mod, inp, out):
                cls = type(mod).__name__
                in_str = _shape_str(inp)
                out_str = _shape_str(out)
                dd = _dtype_device(out)
                line = (
                    f"{mod_name:<50} {cls:<30} {in_str:<35} "
                    f"{out_str:<35} {dd:<25}"
                )
                if stats:
                    line += _stats_str(out)
                print(line)
            return _hook

        h = module.register_forward_hook(_make_hook(name))
        handles.append(h)

    return handles


# ─────────────────────────────────────────────────────────────────────
# 2. ShapeChangeTracer — only log when shapes change
# ─────────────────────────────────────────────────────────────────────

class ShapeChangeTracer:
    """
    Context manager that hooks a model and only prints when the
    output shape differs from the previous module's output.

    Usage:
        with ShapeChangeTracer(model) as tracer:
            out = model(x)
        # hooks are auto-removed on __exit__
    """

    def __init__(
        self,
        model: nn.Module,
        include: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
        exclude: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
        stats: bool = False,
    ):
        self.model = model
        self.include = include
        self.exclude = exclude
        self.stats = stats
        self._handles: list = []
        self._last_shape: Optional[str] = None
        self._step = 0

    def __enter__(self):
        print()
        print("━" * 130)
        print(f"{'Step':<6} {'Module':<45} {'Class':<25} "
              f"{'Output Shape':<35} {'dtype / device':<25}")
        print("━" * 130)

        for name, module in self.model.named_modules():
            if not _matches_filter(module, name, self.include, self.exclude):
                continue

            def _make_hook(mod_name: str):
                def _hook(mod, inp, out):
                    out_str = _shape_str(out)
                    if out_str != self._last_shape:
                        self._step += 1
                        cls = type(mod).__name__
                        dd = _dtype_device(out)
                        line = (
                            f"{self._step:<6} {mod_name:<45} {cls:<25} "
                            f"{out_str:<35} {dd:<25}"
                        )
                        if self.stats:
                            line += _stats_str(out)
                        print(line)
                        self._last_shape = out_str
                return _hook

            h = module.register_forward_hook(_make_hook(name))
            self._handles.append(h)

        return self

    def __exit__(self, *args):
        remove_hooks(self._handles)
        self._handles.clear()
        print("━" * 130)
        print(f"  ({self._step} shape-change events logged)")
        print()


# ─────────────────────────────────────────────────────────────────────
# 3. hook_submodule — hook a specific submodule by dotted path
# ─────────────────────────────────────────────────────────────────────

def hook_submodule(
    model: nn.Module,
    submodule_path: str,
    include: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    exclude: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    verbose: bool = True,
    stats: bool = False,
) -> List[torch.utils.hooks.RemovableHook]:
    """
    Hook only a specific submodule identified by a dotted path.

    Args:
        model:           Root model.
        submodule_path:  E.g. "encoder", "predictor", "patch_embed",
                         "blocks.layers.0".
        include/exclude: Same as register_hooks.
        verbose/stats:   Same as register_hooks.

    Returns:
        List of hook handles.

    Example:
        handles = hook_submodule(model, "patch_embed")
        with torch.no_grad():
            out = model(x)
        remove_hooks(handles)
    """
    # Walk the dotted path
    sub = model
    for attr in submodule_path.split("."):
        if attr.isdigit():
            sub = sub[int(attr)]
        else:
            sub = getattr(sub, attr)

    print(f"\n🔍  Hooking submodule: '{submodule_path}' ({type(sub).__name__})")
    return register_hooks(
        sub, include=include, exclude=exclude, verbose=verbose, stats=stats
    )


# ─────────────────────────────────────────────────────────────────────
# 4. remove_hooks
# ─────────────────────────────────────────────────────────────────────

def remove_hooks(handles: List) -> None:
    """Remove all hooks from a list of handles."""
    for h in handles:
        h.remove()


# ─────────────────────────────────────────────────────────────────────
# 5. summary utility — quick one-liner
# ─────────────────────────────────────────────────────────────────────

def trace_forward(
    model: nn.Module,
    dummy_input: torch.Tensor,
    include: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    exclude: Optional[Sequence[Union[str, Type[nn.Module]]]] = None,
    stats: bool = False,
    shape_change_only: bool = False,
) -> torch.Tensor:
    """
    One-shot: hook → forward → unhook → return output.

    Args:
        model:              Model to trace.
        dummy_input:        Input tensor.
        include/exclude:    Module filters.
        stats:              Print min/max/mean.
        shape_change_only:  Use ShapeChangeTracer instead of full trace.

    Returns:
        Model output tensor.
    """
    if shape_change_only:
        with ShapeChangeTracer(model, include=include, exclude=exclude, stats=stats):
            with torch.no_grad():
                return model(dummy_input)
    else:
        handles = register_hooks(model, include=include, exclude=exclude, stats=stats)
        with torch.no_grad():
            out = model(dummy_input)
        remove_hooks(handles)
        print(_SEP)
        return out


# ═════════════════════════════════════════════════════════════════════
# DEMO — run:  python -m ami.interpretabilty.shape_tracer
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from ami.models.vl_jepa.visual_encoder import VisionEncoder

    print("=" * 80)
    print("  VL_JEPA Shape Tracer — Demo")
    print("=" * 80)

    # ── Build model & dummy input ─────────────────────────────────
    encoder = VisionEncoder(img_size=64, patch_size=8, in_chans=1, depth=4, num_heads=8)
    encoder.eval()

    B = 2
    dummy = torch.randn(B, 1, 64, 64)

    # ── Demo 1: Full verbose trace ────────────────────────────────
    print("\n\n▶ DEMO 1: Full trace with register_hooks (all modules)")
    print("─" * 60)

    handles = register_hooks(encoder, stats=True)
    with torch.no_grad():
        out = encoder(dummy)
    remove_hooks(handles)
    print(f"\n  Final output shape: {list(out.shape)}")

    # ── Demo 2: Filtered trace ────────────────────────────────────
    print("\n\n▶ DEMO 2: Only Conv2d, LayerNorm, Linear")
    print("─" * 60)

    handles = register_hooks(
        encoder,
        include=["Conv2d", "LayerNorm", "Linear"],
        stats=True,
    )
    with torch.no_grad():
        out = encoder(dummy)
    remove_hooks(handles)

    # ── Demo 3: ShapeChangeTracer ─────────────────────────────────
    print("\n\n▶ DEMO 3: ShapeChangeTracer (only log on shape transitions)")
    print("─" * 60)

    with ShapeChangeTracer(encoder, stats=True):
        with torch.no_grad():
            out = encoder(dummy)

    # ── Demo 4: hook_submodule ────────────────────────────────────
    print("\n\n▶ DEMO 4: Hook only 'patch_embed' submodule")
    print("─" * 60)

    handles = hook_submodule(encoder, "patch_embed", stats=True)
    with torch.no_grad():
        out = encoder(dummy)
    remove_hooks(handles)

    print("\n\n▶ DEMO 5: Hook only 'blocks' (Transformer encoder)")
    print("─" * 60)

    handles = hook_submodule(encoder, "blocks", stats=True)
    with torch.no_grad():
        out = encoder(dummy)
    remove_hooks(handles)

    # ── Demo 6: trace_forward one-liner ───────────────────────────
    print("\n\n▶ DEMO 6: trace_forward() one-liner")
    print("─" * 60)

    out = trace_forward(encoder, dummy, stats=True, shape_change_only=True)
    print(f"  Final output shape: {list(out.shape)}")

    print("\n" + "=" * 80)
    print("  ✅ All demos completed — hooks removed cleanly")
    print("=" * 80)
