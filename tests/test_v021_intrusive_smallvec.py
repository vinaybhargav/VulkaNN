"""
Release Gate Tests for VulkaNN v0.2.1:
- SmallVec<int64_t, 6> inline <= 6D views + > 6D dynamic fallback
- Zero C++ host heap allocations during 10,000 chained <= 6D views
- Median view latency < 2.0 us across cpu, vk:0, vk:1
- IntrusivePtr<NativeTensor / TensorStorage / VulkanBuffer> deterministic refcounting
- Concurrent 4-thread [vk:0, vk:1] view + clone + DataParallel 2,000-step stress gate
"""

from __future__ import annotations

import gc
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import vulkann as torch
from vulkann import _vulkann_backend as _backend
from vulkann import nn, optim

DEVICES = ["cpu"] + [f"vk:{i}" for i in range(torch.vulkan.device_count())]
GPU_DEVICES = [d for d in DEVICES if d.startswith("vk:")]


def _dev_id(dev: str) -> int:
    return -1 if dev == "cpu" else int(dev.split(":")[1])


def test_version_and_nanobind_binary_footprint():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 1)
    so_path = _backend.__file__
    assert so_path is not None and os.path.exists(so_path)
    # pybind11 v0.1.0 binary was ~1.15 MiB; nanobind stripped module should be compact.
    size_bytes = os.path.getsize(so_path)
    assert size_bytes < 1600 * 1024, f"Expected compact nanobind .so, got {size_bytes} bytes"


@pytest.mark.parametrize("dev", DEVICES)
def test_zero_heap_allocs_10000_chained_6d_views_and_latency(dev: str):
    torch.vulkan.synchronize_all()
    did = _dev_id(dev)

    base = torch.randn(2, 3, 4, 5, 2, 4, device=dev)
    exp_src = torch.randn(2, 1, 4, 1, 2, 4, device=dev)
    if did >= 0:
        torch.vulkan.synchronize(did)

    # Warm up the thread-local NativeTensor slab pool for peak live view depth
    v1 = base.transpose(1, 4)
    v2 = v1.permute(0, 4, 2, 3, 1, 5)
    v3 = v2.reshape(6, 20, 2, 4)
    v4 = v3.narrow(1, 0, 20)
    cur = v4.reshape(2, 3, 4, 5, 2, 4)
    _ = exp_src.expand(2, 3, 4, 5, 2, 4)
    del v1, v2, v3, v4, cur

    allocs_before = _backend.native_tensor_heap_allocations()
    disp_before = torch.vulkan.recorded_dispatches(did) if did >= 0 else 0

    # 2,000 iterations * 5 chained <= 6D views = 10,000 chained views
    cur = base
    for _ in range(2000):
        v1 = cur.transpose(1, 4)
        v2 = v1.permute(0, 4, 2, 3, 1, 5)
        v3 = v2.reshape(6, 20, 2, 4)
        v4 = v3.narrow(1, 0, 20)
        cur = v4.reshape(2, 3, 4, 5, 2, 4)
    assert cur.shape == (2, 3, 4, 5, 2, 4)
    assert cur.storage_id() == base.storage_id()
    del v1, v2, v3, v4, cur

    allocs_after = _backend.native_tensor_heap_allocations()
    assert allocs_after - allocs_before == 0, (
        f"Expected 0 C++ heap allocations across 10,000 chained <=6D views on {dev}, "
        f"got {allocs_after - allocs_before}"
    )
    if did >= 0:
        assert torch.vulkan.recorded_dispatches(did) == disp_before

    # Measure median view latency (< 2.0 us requirement)
    samples_us = []
    for _ in range(35):
        t0 = time.perf_counter_ns()
        for _ in range(50):
            a = base.transpose(1, 3)
            b = a.permute(0, 2, 1, 4, 3, 5)
            c = base.reshape(6, 20, 8)
            d = c.narrow(1, 4, 10)
            e = exp_src.expand(2, 3, 4, 5, 2, 4)
        dt_ns = time.perf_counter_ns() - t0
        samples_us.append((dt_ns / 1000.0) / (50 * 5))
        del a, b, c, d, e

    median_us = statistics.median(samples_us)
    assert median_us < 2.0, (
        f"Median view latency on {dev} was {median_us:.3f} us (expected < 2.0 us)"
    )


@pytest.mark.parametrize("dev", DEVICES)
def test_smallvec_high_rank_fallback_above_6d(dev: str):
    # Exercises SmallVec<int64_t, 6> dynamic heap spillover for 7D and 8D shapes
    x_np = np.arange(256, dtype=np.float32).reshape(2, 2, 2, 2, 2, 2, 2, 2)
    x = torch.tensor(x_np, device=dev)
    assert x.shape == (2, 2, 2, 2, 2, 2, 2, 2)
    assert isinstance(x._native.shape, tuple)

    vt = x.transpose(0, 7)
    vp = vt.permute(7, 6, 5, 4, 3, 2, 1, 0)
    vs = vp.narrow(0, 0, 1)
    vr = x.reshape(4, 4, 4, 4)
    assert vt.storage_id() == x.storage_id()
    assert vp.storage_id() == x.storage_id()
    assert vs.shape == (1, 2, 2, 2, 2, 2, 2, 2)
    assert vr.shape == (4, 4, 4, 4)
    np.testing.assert_allclose(vr.numpy(), x_np.reshape(4, 4, 4, 4))


def test_intrusive_refcount_and_buffer_release():
    if not GPU_DEVICES:
        pytest.skip("Requires at least one Vulkan device")
    dev = GPU_DEVICES[0]
    did = _dev_id(dev)

    gc.collect()
    torch.vulkan.synchronize_all()
    base_live = _backend.live_allocation_count()

    x = torch.randn(128, 128, device=dev)
    assert x._native.use_count() >= 1
    assert _backend.live_allocation_count() == base_live + 1

    views = [x.transpose(0, 1), x.reshape(64, 256), x[16:64, :]]
    # Views share TensorStorage/VulkanBuffer without allocating new GPU buffers
    assert _backend.live_allocation_count() == base_live + 1

    del views
    del x
    gc.collect()
    torch.vulkan.synchronize(did)
    assert _backend.live_allocation_count() <= base_live


def test_concurrent_4_thread_2000_step_views_clones_and_dataparallel():
    gc.collect()
    torch.vulkan.synchronize_all()
    base_live = _backend.live_allocation_count()

    target_devices = ["vk:0", "vk:1"] if len(GPU_DEVICES) >= 2 else DEVICES
    shared_tensors = {d: torch.randn(16, 32, 8, device=d) for d in target_devices}
    torch.vulkan.synchronize_all()

    # 4 concurrent worker threads * 500 steps = 2,000 concurrent view + clone + compute steps
    def worker(tid: int) -> float:
        acc = 0.0
        n_devs = len(target_devices)
        for step in range(500):
            d_src = target_devices[(tid + step) % n_devs]
            src = shared_tensors[d_src]
            v = src.transpose(1, 2).permute(0, 2, 1).narrow(1, 4, 16)
            c = v.clone()
            y = (c * 1.25).reshape(16, 128)
            if step % 25 == 0 and n_devs >= 2:
                d_dst = target_devices[(tid + step + 1) % n_devs]
                moved = y.to(d_dst)
                assert moved.shape == (16, 128)
            if step == 499:
                acc = float(y.sum().item())
        return acc

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, t) for t in range(4)]
        results = [f.result() for f in futures]

    assert len(results) == 4
    assert all(np.isfinite(r) for r in results)

    # Also verify MultiGPU / DataParallel forward + backward + optimizer parity
    if len(GPU_DEVICES) >= 2:
        torch.manual_seed(42)
        model_single = nn.Sequential(
            nn.Linear(32, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        ).to("vk:0")

        model_dp_base = nn.Sequential(
            nn.Linear(32, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        ).to("vk:0")
        model_dp_base.load_state_dict(model_single.state_dict())
        dp_model = nn.DataParallel(model_dp_base, device_ids=["vk:0", "vk:1"], balance="auto")

        opt_single = optim.AdamW(model_single.parameters(), lr=1e-3)
        opt_dp = optim.AdamW(dp_model.parameters(), lr=1e-3)

        for _ in range(10):
            xb = torch.randn(32, 32, device="vk:0")
            target = torch.randn(32, 16, device="vk:0")

            opt_single.zero_grad()
            loss_s = ((model_single(xb) - target) ** 2).mean()
            loss_s.backward()
            opt_single.step()

            opt_dp.zero_grad()
            loss_d = ((dp_model(xb) - target) ** 2).mean()
            loss_d.backward()
            opt_dp.step()

        for p_s, p_d in zip(model_single.parameters(), model_dp_base.parameters()):
            np.testing.assert_allclose(p_s.numpy(), p_d.numpy(), rtol=1e-3, atol=1e-4)

        del p_s, p_d
        del dp_model, model_dp_base, model_single, opt_single, opt_dp, xb, target, loss_s, loss_d

    shared_tensors.clear()
    gc.collect()
    torch.vulkan.synchronize_all()
    assert _backend.live_allocation_count() <= base_live
