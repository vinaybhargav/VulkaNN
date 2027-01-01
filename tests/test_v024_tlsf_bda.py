import inspect
import pytest
import vulkann as torch
import vulkann.nn as nn
import vulkann.optim as optim
from test_settings import GPU_DEVICES, PREFERRED_VK_DEVICE as VK_DEV
from vulkann import _vulkann_backend as _backend

pytestmark = pytest.mark.skipif(not GPU_DEVICES, reason="requires a Vulkan device")


def test_version_024():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 4)


def test_tlsf_suballoc_coalescing_latency_and_zero_driver_allocs():
    dev_idx = torch.Device(VK_DEV).index
    stats = _backend.benchmark_tlsf_alloc_free(dev_idx, 4096, 20000)
    assert stats["driver_alloc_delta"] == 0
    assert stats["ns_per_alloc_free"] < 150.0, (
        f"Expected TLSF sub-alloc + coalescing < 150 ns, got {stats['ns_per_alloc_free']:.1f} ns"
    )


def test_bda_enabled_and_data_ptr_offset():
    dev_idx = torch.Device(VK_DEV).index
    props = torch.vulkan.get_device_properties(dev_idx)
    if not props.get("has_buffer_device_address", False):
        pytest.skip(f"{VK_DEV} does not advertise VK_KHR_buffer_device_address")
    assert torch.vulkan.has_bda(VK_DEV) is True

    t = torch.randn(16, device=VK_DEV)
    base_ptr = t._native.data_ptr()
    assert base_ptr != 0
    view = t[4:]
    assert view._native.data_ptr() == base_ptr + 4 * t._native.itemsize()


def test_device_mismatch_raises_before_push_constants():
    if len(GPU_DEVICES) < 2:
        pytest.skip("requires 2 Vulkan GPUs")

    a = torch.randn(8, 8, device="vk:0")
    b = torch.randn(8, 8, device="vk:1")

    with pytest.raises(RuntimeError, match="vk:0"):
        _ = a + b

    with pytest.raises(RuntimeError, match="same device|Device mismatch"):
        _ = b._native.binary_op(0, a._native)


def test_memory_summary_and_callsite_leak_attribution():
    retained = torch.randn(256, 256, device=VK_DEV)
    leak_line = inspect.currentframe().f_lineno - 1

    summary = torch.vulkan.memory_summary(VK_DEV)
    assert summary["allocated_bytes"] >= 256 * 256 * 4
    assert summary["reserved_bytes"] >= summary["allocated_bytes"]
    assert summary["slab_count"] >= 1
    assert any(
        s["file"].endswith("test_v024_tlsf_bda.py") and s["line"] == leak_line
        for s in summary["sites"]
    ), f"Expected call-site line {leak_line} in sites: {summary['sites']}"

    snap = torch.vulkan.memory_snapshot(VK_DEV)
    assert any(
        (not blk["is_free"])
        and blk["file"].endswith("test_v024_tlsf_bda.py")
        and blk["line"] == leak_line
        for blk in snap
    )
    del retained


def test_1000_step_multigpu_transformer_zero_fragmentation_growth():
    if len(GPU_DEVICES) < 2:
        pytest.skip("requires 2 Vulkan GPUs")

    model = nn.Sequential(
        nn.Linear(32, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
    ).to("vk:0")
    dp = nn.DataParallel(model, device_ids=["all"], balance="auto")
    opt = optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(16, 32, device="vk:0")
    y = torch.randn(16, 32, device="vk:0")

    # Warmup 20 steps so arenas and optimizer state stabilize
    for _ in range(20):
        opt.zero_grad()
        loss = ((dp(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    torch.vulkan.synchronize_all()

    res_before_0 = torch.vulkan.reserved_arena_bytes(0)
    res_before_1 = torch.vulkan.reserved_arena_bytes(1)
    frag_before_0 = torch.vulkan.memory_summary("vk:0")["fragmentation_ratio"]
    frag_before_1 = torch.vulkan.memory_summary("vk:1")["fragmentation_ratio"]

    for _ in range(1000):
        opt.zero_grad()
        loss = ((dp(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    torch.vulkan.synchronize_all()

    res_after_0 = torch.vulkan.reserved_arena_bytes(0)
    res_after_1 = torch.vulkan.reserved_arena_bytes(1)
    assert res_after_0 == res_before_0
    assert res_after_1 == res_before_1
    assert torch.vulkan.memory_summary("vk:0")["fragmentation_ratio"] <= frag_before_0 + 0.05
    assert torch.vulkan.memory_summary("vk:1")["fragmentation_ratio"] <= frag_before_1 + 0.05
