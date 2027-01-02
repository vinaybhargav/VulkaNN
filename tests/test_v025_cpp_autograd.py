import inspect
import pytest
import vulkann as torch
import vulkann.nn as nn
import vulkann.optim as optim
from test_settings import GPU_DEVICES, PREFERRED_VK_DEVICE as VK_DEV
from vulkann import _vulkann_backend as _backend

pytestmark = pytest.mark.skipif(not GPU_DEVICES, reason="requires a Vulkan device")


def test_version_025():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 5)


def test_cpp_autograd_per_node_overhead_under_1us():
    cpu_stats = _backend.benchmark_cpp_autograd_overhead(-1, 64, 50)
    assert cpu_stats["ns_per_node"] < 1000.0, (
        f"Expected C++ autograd CPU overhead < 1000 ns/node, got {cpu_stats['ns_per_node']:.1f} ns"
    )
    dev_idx = torch.Device(VK_DEV).index
    gpu_stats = _backend.benchmark_cpp_autograd_overhead(dev_idx, 64, 50)
    assert gpu_stats["ns_per_node"] < 1000.0, (
        f"Expected C++ autograd {VK_DEV} overhead < 1000 ns/node, got {gpu_stats['ns_per_node']:.1f} ns"
    )


def test_detect_anomaly_catches_nan_without_midstep_stalls():
    x = torch.tensor([1.0, 2.0, 3.0], device=VK_DEV, requires_grad=True)
    zero = torch.tensor([0.0, 0.0, 0.0], device=VK_DEV, requires_grad=True)

    with torch.debug.detect_anomaly(True):
        y = x / zero
        fwd_line = inspect.currentframe().f_lineno - 1
        loss = y.sum()
        with pytest.raises(RuntimeError, match="Anomaly detected"):
            loss.backward()

    # Ensure anomaly state is cleanly popped
    assert _backend.detect_anomaly_enabled() is False
    assert fwd_line > 0


def test_grad_monitor_detached_layer_and_update_ratios():
    class DetachedModel(nn.Module):
        def __init__(self, dev):
            super().__init__()
            self.l1 = nn.Linear(8, 8, device=dev)
            self.detached = nn.Linear(8, 8, device=dev)
            self.l2 = nn.Linear(8, 4, device=dev)

        def forward(self, x):
            h = self.l1(x).relu()
            _ = self.detached(h.detach())
            return self.l2(h)

    model = DetachedModel(VK_DEV)
    mon = torch.debug.GradMonitor(model)
    x = torch.randn(4, 8, device=VK_DEV)
    loss = model(x).sum()
    loss.backward()

    report = mon.check()
    assert "detached.weight" in report["detached_params"]
    assert "detached.bias" in report["detached_params"]
    assert "l1.weight" in report["update_ratios"]
    assert "l2.weight" in report["grad_norms"]


def test_compare_devices_and_overfit_single_batch():
    if len(GPU_DEVICES) < 2:
        pytest.skip("requires 2 Vulkan GPUs")

    torch.manual_seed(123)
    model = nn.Sequential(
        nn.Linear(8, 16),
        nn.ReLU(),
        nn.Linear(16, 4),
    )
    x = torch.randn(4, 8, device="cpu", requires_grad=True)
    report = torch.debug.compare_devices(model, x, devices=["vk:0", "vk:1"])
    for lname, metrics in report["layers"]["vk:1"].items():
        assert metrics["max_abs"] < 1e-4, f"Layer {lname} diverged: {metrics}"
        assert metrics["cosine_sim"] > 0.999
    for pname, metrics in report["grads"]["vk:1"].items():
        assert metrics["max_abs"] < 1e-4, f"Grad {pname} diverged: {metrics}"

    # overfit_single_batch on vk:1
    m_vk1 = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).to(VK_DEV)
    opt = optim.AdamW(m_vk1.parameters(), lr=5e-2)
    xb = torch.randn(8, 8, device=VK_DEV)
    yb = torch.randn(8, 4, device=VK_DEV)
    losses = torch.debug.overfit_single_batch(
        m_vk1, xb, yb, lambda p, t: ((p - t) ** 2).mean(), opt, steps=15
    )
    assert losses[-1] < losses[0]


def test_multigpu_parallel_cpp_backward_parity():
    if len(GPU_DEVICES) < 2:
        pytest.skip("requires 2 Vulkan GPUs")

    torch.manual_seed(7)
    base = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8)).to("vk:0")
    ref = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8)).to(VK_DEV)
    ref.load_state_dict({k: v.detach().to(VK_DEV) for k, v in base.state_dict().items()})

    dp = nn.DataParallel(base, device_ids=["all"], balance="auto")
    x = torch.randn(16, 16, device="vk:0")
    y = torch.randn(16, 8, device="vk:0")

    loss_dp = ((dp(x) - y) ** 2).mean()
    loss_dp.backward()

    loss_ref = ((ref(x.to(VK_DEV)) - y.to(VK_DEV)) ** 2).mean()
    loss_ref.backward()

    for pb, pr in zip(base.parameters(), ref.parameters()):
        assert torch.allclose(pb.grad.cpu(), pr.grad.cpu(), rtol=1e-4, atol=1e-5)

    drift = torch.debug.check_replica_drift(dp)
    for val in drift.values():
        assert val < 1e-5
