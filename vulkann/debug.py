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
