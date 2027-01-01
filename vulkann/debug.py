"""
VulkaNN Debugging & Diagnostics (`vulkann.debug`)
- `warn_on_sync`: Detect accidental blocking GPU->CPU fence waits in hot loops
- `crash_breadcrumbs`: Per-device host-coherent command-buffer markers
- `recent_breadcrumbs`: Inspect per-device kernel dispatch breadcrumbs
"""

from __future__ import annotations

import traceback
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

from . import _vulkann_backend as _backend
from .tensor import Device


def _resolve_dev_id(device: str | Device | int) -> int:
    if isinstance(device, int):
        return device
    dev = Device(device)
    if dev.type != "vk":
        raise ValueError(f"Expected Vulkan device ('vk:0', ...), got {device!r}")
    return dev.index


def set_crash_breadcrumbs(enabled: bool) -> None:
    """Globally enable or disable per-dispatch Vulkan crash breadcrumbs."""
    _backend.set_crash_breadcrumbs(bool(enabled))


def crash_breadcrumbs_enabled() -> bool:
    """Return whether per-dispatch crash breadcrumbs are currently enabled."""
    return bool(_backend.crash_breadcrumbs_enabled())


@contextmanager
def crash_breadcrumbs(enabled: bool = True) -> Iterator[None]:
    """Context manager enabling per-dispatch crash breadcrumbs."""
    prev = crash_breadcrumbs_enabled()
    set_crash_breadcrumbs(enabled)
    try:
        yield
    finally:
        set_crash_breadcrumbs(prev)


def recent_breadcrumbs(device: str | Device | int = "vk:0") -> list[dict]:
    """Return recent kernel dispatch breadcrumbs recorded on a Vulkan device."""
    return list(_backend.recent_breadcrumbs(_resolve_dev_id(device)))


def sync_event_count() -> int:
    """Total number of GPU->CPU synchronization events observed in this process."""
    return int(_backend.sync_event_count())


@contextmanager
def warn_on_sync(action: str = "warn") -> Iterator[None]:
    """Flag accidental blocking GPU->CPU synchronizations inside hot loops.

    Args:
        action: ``"warn"`` to emit a ``RuntimeWarning`` with stack trace, or
            ``"raise"`` to raise ``RuntimeError`` immediately on sync.
    """
    if action not in ("warn", "raise"):
        raise ValueError(f"warn_on_sync action must be 'warn' or 'raise', got {action!r}")

    def _on_sync(dev_id: int, reason: str) -> None:
        frames = "".join(traceback.format_stack(limit=8)[:-1])
        msg = f"Blocking GPU->CPU sync detected on vk:{dev_id} ({reason})\n{frames}"
        if action == "raise":
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    _backend.set_sync_callback(_on_sync)
    _backend.push_sync_warn(2 if action == "raise" else 1)
    try:
        yield
    finally:
        _backend.pop_sync_warn()
        _backend.set_sync_callback(None)


@contextmanager
def detect_anomaly(mode: bool = True) -> Iterator[None]:
    """Zero-stall GPU NaN/Inf sentinel context manager.

    When enabled, backward dispatches record non-finite outputs into a per-device
    64-byte host-coherent sentinel buffer without mid-step host synchronization
    and raise a ``RuntimeError`` pointing to the failing backward op and forward line.
    """
    _backend.push_detect_anomaly(bool(mode))
    try:
        yield
    finally:
        _backend.pop_detect_anomaly()


class GradMonitor:
    """Training health doctor for parameter gradients, update ratios, and activations."""

    def __init__(self, model) -> None:
        self.model = model
        self._prev_norms: dict[str, float] = {}
        self._saturation_stats: dict[str, dict[str, float]] = {}
        self._hooks: list = []

    def attach_activation_hooks(self) -> None:
        """Wrap forward on Snake/GDN layers to track activation saturation."""
        self.remove_hooks()
        for name, mod in self.model.named_modules():
            cls_name = type(mod).__name__
            if "Snake" in cls_name or "GDN" in cls_name:
                orig_fwd = mod.forward

                def _make_wrapped(layer_name: str, fn):
                    def _wrapped(*args, **kwargs):
                        out = fn(*args, **kwargs)
                        t = out[0] if isinstance(out, (tuple, list)) else out
                        if hasattr(t, "abs"):
                            max_val = float(t.abs().max().item())
                            sat_frac = float((t.abs() > 1e4).float().mean().item())
                            self._saturation_stats[layer_name] = {
                                "max_abs": max_val,
                                "sat_fraction": sat_frac,
                            }
                        return out

                    return _wrapped

                mod.forward = _make_wrapped(name, orig_fwd)
                self._hooks.append((mod, orig_fwd))

    def remove_hooks(self) -> None:
        for mod, orig_fwd in self._hooks:
            mod.forward = orig_fwd
        self._hooks.clear()

    def snapshot_weights(self) -> None:
        """Record parameter L2 norms before optimizer.step() for update-ratio tracking."""
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self._prev_norms[name] = float((p.detach() * p.detach()).sum().sqrt().item())

    def check(self) -> dict:
        """Inspect gradients and weights and return a training health report."""
        detached_params: list[str] = []
        grad_norms: dict[str, float] = {}
        update_ratios: dict[str, float] = {}
        fp16_underflow_pct: dict[str, float] = {}
        non_finite_params: list[str] = []

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                detached_params.append(name)
                continue
            g = p.grad.detach()
            g_f32 = g.float() if g.dtype.name != "float32" else g
            gnorm = float((g_f32 * g_f32).sum().sqrt().item())
            grad_norms[name] = gnorm
            if gnorm != gnorm or gnorm == float("inf"):
                non_finite_params.append(name)

            w_f32 = p.detach().float() if p.dtype.name != "float32" else p.detach()
            wnorm = float((w_f32 * w_f32).sum().sqrt().item())
            if wnorm > 1e-12:
                update_ratios[name] = gnorm / wnorm
            else:
                update_ratios[name] = 0.0

            if p.dtype.name == "float16":
                zero_frac = float((g_f32.abs() < 6e-8).float().mean().item()) * 100.0
                fp16_underflow_pct[name] = zero_frac

        return {
            "detached_params": detached_params,
            "grad_norms": grad_norms,
            "update_ratios": update_ratios,
            "fp16_underflow_pct": fp16_underflow_pct,
            "non_finite_params": non_finite_params,
            "activation_saturation": dict(self._saturation_stats),
        }


def overfit_single_batch(
    model,
    x,
    y,
    loss_fn,
    optimizer,
    steps: int = 30,
) -> list[float]:
    """Run ``steps`` training iterations on a single batch and return the loss curve."""
    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def compare_devices(
    model,
    x,
    devices: list[str] | None = None,
    loss_fn=None,
) -> dict:
    """Compare layer-by-layer forward activations and parameter grads across devices."""
    import copy
    import math

    if devices is None:
        devices = ["vk:0", "vk:1"]

    ref_dev = devices[0]
    per_dev_outputs: dict[str, dict[str, list[float]]] = {}
    per_dev_grads: dict[str, dict[str, list[float]]] = {}

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    x_cpu = x.detach().cpu().clone()

    for dev in devices:
        m = copy.deepcopy(model)
        m.to(dev)
        for k, v in m.state_dict().items():
            if k in base_state:
                v.copy_(base_state[k].to(dev))
        m.zero_grad()

        layer_outs: dict[str, list[float]] = {}
        wrapped_mods = []
        for lname, mod in m.named_modules():
            if lname == "":
                continue
            orig_fwd = mod.forward

            def _make_wrapped(n: str, fn):
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    if hasattr(t, "detach"):
                        layer_outs[n] = [
                            float(v) for v in t.detach().cpu().float().reshape(-1).tolist()
                        ]
                    return out

                return _wrapped

            mod.forward = _make_wrapped(lname, orig_fwd)
            wrapped_mods.append((mod, orig_fwd))

        x_dev = x_cpu.to(dev)
        x_dev.requires_grad = bool(x.requires_grad)
        try:
            out = m(x_dev)
        finally:
            for mod, orig_fwd in wrapped_mods:
                mod.forward = orig_fwd

        loss = loss_fn(out) if loss_fn is not None else out.float().sum()
        loss.backward()

        grads: dict[str, list[float]] = {}
        for pname, p in m.named_parameters():
            if p.grad is not None:
                grads[pname] = [
                    float(v) for v in p.grad.detach().cpu().float().reshape(-1).tolist()
                ]

        per_dev_outputs[dev] = layer_outs
        per_dev_grads[dev] = grads

    def _diff_metrics(a: list[float], b: list[float]) -> dict[str, float]:
        if not a or len(a) != len(b):
            return {"max_abs": float("inf"), "cosine_sim": 0.0}
        max_abs = max(abs(x_i - y_i) for x_i, y_i in zip(a, b))
        dot = sum(x_i * y_i for x_i, y_i in zip(a, b))
        na = math.sqrt(sum(x_i * x_i for x_i in a))
        nb = math.sqrt(sum(y_i * y_i for y_i in b))
        cos = dot / max(na * nb, 1e-12) if (na > 0.0 or nb > 0.0) else 1.0
        return {"max_abs": max_abs, "cosine_sim": cos}

    report: dict[str, dict] = {"devices": devices, "layers": {}, "grads": {}}
    for dev in devices[1:]:
        layer_table: dict[str, dict[str, float]] = {}
        for lname, ref_vals in per_dev_outputs[ref_dev].items():
            if lname in per_dev_outputs[dev]:
                layer_table[lname] = _diff_metrics(ref_vals, per_dev_outputs[dev][lname])
        grad_table: dict[str, dict[str, float]] = {}
        for pname, ref_g in per_dev_grads[ref_dev].items():
            if pname in per_dev_grads[dev]:
                grad_table[pname] = _diff_metrics(ref_g, per_dev_grads[dev][pname])
        report["layers"][dev] = layer_table
        report["grads"][dev] = grad_table
    return report


def check_replica_drift(dp_model) -> dict[str, float]:
    """Return max absolute parameter drift between DataParallel/MultiGPU replicas."""
    replicas = getattr(dp_model, "_replicas", None)
    if not replicas or len(replicas) < 2:
        return {}
    base = {k: v.detach().cpu().float() for k, v in replicas[0].state_dict().items()}
    drift: dict[str, float] = {}
    for idx, rep in enumerate(replicas[1:], start=1):
        max_diff = 0.0
        for k, v in rep.state_dict().items():
            if k in base:
                d = float((v.detach().cpu().float() - base[k]).abs().max().item())
                if d > max_diff:
                    max_diff = d
        drift[f"replica_{idx}"] = max_diff
    return drift
