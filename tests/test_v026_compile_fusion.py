import time
import pytest
import vulkann as torch
import vulkann.nn as nn
import vulkann.optim as optim
from test_settings import GPU_DEVICES, PREFERRED_VK_DEVICE as VK_DEV
from vulkann import _vulkann_backend as _backend

pytestmark = pytest.mark.skipif(not GPU_DEVICES, reason="requires a Vulkan device")


def test_version_026():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 6)


def test_symint_20_sequence_lengths_zero_recompiles():
    _backend.jit_clear_cache()

    def fused_block(x, bias, w):
        h = ((x + bias) * 1.5).silu().relu() + (x * 0.25)
        return h @ w

    compiled_fn = torch.compile(fused_block)
    w = torch.randn(64, 32, device=VK_DEV)

    compile_count_after_first = None
    for idx in range(20):
        seq_len = 8 + idx * 4
        x = torch.randn(2, seq_len, 64, device=VK_DEV)
        bias = torch.randn(2, seq_len, 64, device=VK_DEV)

        out_c = compiled_fn(x, bias, w)
        out_e = fused_block(x, bias, w)
        assert torch.allclose(out_c.cpu(), out_e.cpu(), rtol=1e-4, atol=1e-4)

        if idx == 0:
            compile_count_after_first = _backend.jit_compile_count()
        else:
            assert _backend.jit_compile_count() == compile_count_after_first

    report = torch.compile.explain(compiled_fn)
    assert len(report.fused_kernels) >= 1
    assert report.graph_breaks == []


def test_libslang_fusion_speedup_and_liveness_vram_savings():
    def deep_pointwise_chain(x, y):
        a = (x + y).relu()
        b = (a * 1.25 + 0.5).silu()
        c = (b - 0.1).tanh()
        d = (c * 0.8 + x).sigmoid()
        e = (d * y + a).relu()
        return (e + c) * 0.5

    x = torch.randn(16, 256, 256, device=VK_DEV)
    y = torch.randn(16, 256, 256, device=VK_DEV)

    report = torch.compile.explain(deep_pointwise_chain, x, y)
    assert len(report.fused_kernels) >= 1
    assert report.liveness.savings_pct >= 25.0, (
        f"Expected >= 25% VRAM liveness savings, got {report.liveness.savings_pct:.1f}%"
    )
    assert "Liveness Aliasing:" in str(report)

    compiled_fn = torch.compile(deep_pointwise_chain)
    # Warmup both paths
    for _ in range(5):
        _ = deep_pointwise_chain(x, y)
        _ = compiled_fn(x, y)
    torch.vulkan.synchronize(VK_DEV)

    t0 = time.perf_counter()
    for _ in range(25):
        _ = deep_pointwise_chain(x, y)
    torch.vulkan.synchronize(VK_DEV)
    eager_dt = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        out_c = compiled_fn(x, y)
    torch.vulkan.synchronize(VK_DEV)
    comp_dt = time.perf_counter() - t1

    out_e = deep_pointwise_chain(x, y)
    assert torch.allclose(out_c.cpu(), out_e.cpu(), rtol=1e-4, atol=1e-4)
    assert eager_dt / max(comp_dt, 1e-9) >= 1.8, (
        f"Expected >= 1.8x speedup, got {eager_dt / max(comp_dt, 1e-9):.2f}x "
        f"(eager={eager_dt:.4f}s, compiled={comp_dt:.4f}s)"
    )


def test_explain_reports_graph_break_location():
    def bad_fn(x):
        if x.sum().item() > 0:
            return x + 1.0
        return x - 1.0

    x = torch.randn(4, 8, device=VK_DEV)
    report = torch.compile.explain(bad_fn, x)
    assert len(report.graph_breaks) >= 1
    assert any("item" in gb.reason for gb in report.graph_breaks)


def test_compiled_multigpu_dynamic_rebalance_parity():
    if len(GPU_DEVICES) < 2:
        pytest.skip("requires 2 Vulkan GPUs")

    torch.manual_seed(42)
    m_eager = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8)).to(VK_DEV)
    m_dp_base = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8)).to("vk:0")
    m_dp_base.load_state_dict({k: v.detach().to("vk:0") for k, v in m_eager.state_dict().items()})

    dp = nn.DataParallel(m_dp_base, device_ids=["all"], balance="auto")
    compiled_dp = torch.compile(dp)

    opt_e = optim.SGD(m_eager.parameters(), lr=1e-2)
    opt_d = optim.SGD(m_dp_base.parameters(), lr=1e-2)

    for step in range(50):
        bsz = 12 if (step % 2 == 0) else 20
        xb = torch.randn(bsz, 16, device="vk:0")
        yb = torch.randn(bsz, 8, device="vk:0")

        opt_e.zero_grad()
        loss_e = ((m_eager(xb.to(VK_DEV)) - yb.to(VK_DEV)) ** 2).mean()
        loss_e.backward()
        opt_e.step()

        opt_d.zero_grad()
        loss_d = ((compiled_dp(xb) - yb) ** 2).mean()
        loss_d.backward()
        opt_d.step()

    for pe, pd in zip(m_eager.parameters(), m_dp_base.parameters()):
        assert torch.allclose(pe.cpu(), pd.cpu(), rtol=1e-3, atol=1e-4)
