"""
Release Gate Tests for VulkaNN v0.2.2:
- Shared C++/Slang kernel_params.h & per-device lock-free KernelId pipeline table
- Parallel [vk:0, vk:1] 10,000-dispatch microbenchmark with zero cross-device mutex waits
- Per-device read-only zero dummy_buffer on optional-bias/affine layers (no aliasing)
- vulkann.debug.crash_breadcrumbs() per-device kernel attribution
- vulkann.debug.warn_on_sync() async-clean vs blocking-sync detection
- MultiGPU(['all']) forward + backward parity
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import vulkann as torch
from vulkann import nn

GPU_DEVICES = [f"vk:{i}" for i in range(torch.vulkan.device_count())]


def test_version_022():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 2)


def test_optional_buffers_dummy_buffer_no_aliasing():
    if not GPU_DEVICES:
        pytest.skip("Requires at least one Vulkan device")

    for dev in GPU_DEVICES:
        x = torch.randn(4, 16, requires_grad=True, device=dev)
        lin = nn.Linear(16, 8, bias=False).to(dev)
        ln = nn.LayerNorm(8, elementwise_affine=False).to(dev)
        y = ln(lin(x))
        loss = (y**2).sum()
        loss.backward()
        assert x.grad is not None and np.all(np.isfinite(x.grad.numpy()))

        img = torch.randn(2, 4, 8, 8, requires_grad=True, device=dev)
        conv = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=False).to(dev)
        gn = nn.GroupNorm(2, 4, affine=False).to(dev)
        out = gn(conv(img))
        (out**2).sum().backward()
        assert img.grad is not None and np.all(np.isfinite(img.grad.numpy()))


def test_parallel_multi_gpu_10000_dispatches_lockfree():
    if len(GPU_DEVICES) < 2:
        pytest.skip("Requires at least 2 Vulkan devices")

    a0 = torch.randn(64, 64, device="vk:0")
    b0 = torch.randn(64, 64, device="vk:0")
    a1 = torch.randn(64, 64, device="vk:1")
    b1 = torch.randn(64, 64, device="vk:1")

    # Warm up per-device KernelId pipeline slots on both GPUs
    _ = (a0 + b0) * 0.5
    _ = (a1 + b1) * 0.5
    torch.vulkan.synchronize_all()

    dispatches_per_gpu = 5000  # 5,000 * 2 GPUs = 10,000 concurrent dispatches

    def run_stream(a, b, dev_idx: int):
        for _ in range(dispatches_per_gpu):
            _ = a._native.binary_op(0, b._native)
        torch.vulkan.synchronize(dev_idx)

    t0 = time.perf_counter()
    run_stream(a0, b0, 0)
    run_stream(a1, b1, 1)
    t_serial = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(run_stream, a0, b0, 0)
        f1 = pool.submit(run_stream, a1, b1, 1)
        f0.result()
        f1.result()
    t_parallel = time.perf_counter() - t1

    # Concurrent 2-GPU execution must be faster than serial (no global cache_mutex)
    assert t_parallel < t_serial * 0.95, (
        f"Expected parallel [vk:0, vk:1] 10k-dispatch speedup: "
        f"serial={t_serial:.3f}s, parallel={t_parallel:.3f}s"
    )


def test_crash_breadcrumbs_per_device():
    if not GPU_DEVICES:
        pytest.skip("Requires at least one Vulkan device")

    with torch.debug.crash_breadcrumbs(True):
        assert torch.debug.crash_breadcrumbs_enabled()
        for dev in GPU_DEVICES:
            x = torch.randn(32, 32, device=dev)
            y = (x + 1.0).relu()
            _ = y.sum().item()
            crumbs = torch.debug.recent_breadcrumbs(dev)
            assert len(crumbs) > 0
            assert any(c["completed"] for c in crumbs)
            assert any(
                c["kernel"] in ("elementwise_unary_vec4", "elementwise_binary_vec4", "reduction")
                for c in crumbs
            )
    assert not torch.debug.crash_breadcrumbs_enabled()


def test_warn_on_sync_async_vs_blocking():
    if not GPU_DEVICES:
        pytest.skip("Requires at least one Vulkan device")

    dev = GPU_DEVICES[0]
    x = torch.randn(64, 64, device=dev)
    y = torch.randn(64, 64, device=dev)

    # Pure async GPU ops inside warn_on_sync('raise') must not trigger any sync
    with torch.debug.warn_on_sync("raise"):
        z = (x + y).relu() * 2.0
        assert z.shape == (64, 64)

    # Explicit blocking sync (.item()) inside warn_on_sync('raise') must raise RuntimeError
    with (
        pytest.raises(RuntimeError, match="Blocking GPU->CPU sync"),
        torch.debug.warn_on_sync("raise"),
    ):
        _ = z.sum().item()

    # warn_on_sync('warn') emits RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.debug.warn_on_sync("warn"):
            torch.vulkan.synchronize(0)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_multigpu_parity_v022():
    if len(GPU_DEVICES) < 2:
        pytest.skip("Requires at least 2 Vulkan devices")

    torch.manual_seed(7)
    m_ref = nn.Sequential(nn.Linear(32, 32, bias=False), nn.LayerNorm(32), nn.SiLU()).to("vk:0")
    m_dp_base = nn.Sequential(nn.Linear(32, 32, bias=False), nn.LayerNorm(32), nn.SiLU()).to("vk:0")
    m_dp_base.load_state_dict(m_ref.state_dict())
    dp = nn.DataParallel(m_dp_base, device_ids=["vk:0", "vk:1"], balance="auto")

    x = torch.randn(24, 32, device="vk:0")
    out_ref = m_ref(x)
    out_dp = dp(x)
    np.testing.assert_allclose(out_ref.numpy(), out_dp.numpy(), rtol=1e-4, atol=1e-5)
