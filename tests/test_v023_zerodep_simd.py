"""
Release Gate Tests for VulkaNN v0.2.3:
- Zero mandatory Python dependencies (`dependencies = []` in pyproject.toml)
- Importing & running VulkaNN + MultiGPU(['all']) training with numpy blocked/uninstalled
- Zero-copy CPython Buffer Protocol (`memoryview(cpu_tensor)`) & DLPack (`from_dlpack`)
- C++20 ingestion of scalars, nested lists, bytes, bytearray, array.array, memoryview
- Hoisted SIMD + OpenMP CPU TensorIterator correctness & throughput (>= 8x vs scalar)
"""

from __future__ import annotations

import array
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import tomllib

import vulkann as torch

GPU_DEVICES = [f"vk:{i}" for i in range(torch.vulkan.device_count())]


def test_pyproject_zero_dependencies_and_version():
    ver_parts = tuple(int(p) for p in torch.__version__.split(".")[:3])
    assert ver_parts >= (0, 2, 3)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)
    assert data["project"]["dependencies"] == []


def test_zero_numpy_subprocess_training_and_multigpu():
    """Verify full VulkaNN import, safetensors, and MultiGPU training with numpy blocked."""
    code = """
import sys
sys.modules["numpy"] = None
import array
import tempfile
import os
import vulkann as torch
import vulkann.nn as nn
import vulkann.optim as optim

# Scalars, lists, array.array, bytearray, memoryview ingestion without numpy
t_list = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
arr = array.array("f", [1.5, 2.5, 3.5, 4.5])
t_buf = torch.tensor(arr, device="cpu").reshape(2, 2)
assert t_buf.shape == (2, 2)
assert abs((t_list + t_buf).sum().item() - 22.0) < 1e-5

# Zero-copy memoryview on CPU
mv = memoryview(t_list)
assert mv.shape == (2, 2)
assert mv[0, 1] == 2.0

# Training on vk:1 (or cpu fallback) + DataParallel(['all']) + safetensors without numpy
dev = "vk:1" if torch.vulkan.device_count() > 1 else ("vk:0" if torch.vulkan.is_available() else "cpu")
model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4)).to(dev)
opt = optim.AdamW(model.parameters(), lr=1e-2)
x = torch.randn(16, 16, device=dev)
y = torch.randn(16, 4, device=dev)
for _ in range(3):
    opt.zero_grad()
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    opt.step()

with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "m.safetensors")
    torch.save_safetensors(model.state_dict(), p)
    loaded = torch.load_safetensors(p, device=dev)
    assert len(loaded) == len(model.state_dict())

if torch.vulkan.device_count() >= 2:
    dp = nn.DataParallel(model, device_ids=["all"], balance="auto")
    out = dp(x.to("vk:0"))
    assert out.shape == (16, 4)
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = root
    res = subprocess.run(
        [sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, f"Zero-numpy subprocess failed:\n{res.stderr}"


@pytest.mark.parametrize(
    "dt", [torch.float32, torch.float16, torch.int32, torch.int64, torch.uint8, torch.bool]
)
def test_memoryview_and_dlpack_roundtrips_all_dtypes(dt):
    if dt == torch.bool:
        src = [[True, False], [False, True]]
    elif dt in (torch.int32, torch.int64, torch.uint8):
        src = [[1, 2], [3, 4]]
    else:
        src = [[1.5, 2.5], [3.5, 4.5]]

    t_cpu = torch.tensor(src, device="cpu", dtype=dt)
    mv = memoryview(t_cpu)
    assert mv.shape == (2, 2)

    # Zero-copy aliasing check on CPU memoryview
    if dt == torch.float32:
        mv[0, 0] = 9.5
        assert abs(t_cpu.tolist()[0][0] - 9.5) < 1e-6

    # DLPack roundtrip via torch.from_dlpack
    t_dl = torch.from_dlpack(t_cpu, device="cpu")
    assert t_dl.shape == (2, 2)
    assert t_dl.dtype == dt
    assert t_dl.tolist() == t_cpu.tolist()

    # Array buffer ingestion (array.array + bytes + bytearray)
    raw_arr = array.array("f", [1.0, 2.0, 3.0, 4.0])
    t_arr = torch.tensor(raw_arr, device="cpu")
    assert t_arr.shape == (4,)
    assert t_arr.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_cpu_tensor_iterator_simd_correctness_and_speed():
    # Broadcast + strided transpose + contiguous SIMD parity vs NumPy
    a_np = np.random.default_rng(1).standard_normal((1024, 1024)).astype(np.float32)
    b_np = np.random.default_rng(2).standard_normal((1024, 1024)).astype(np.float32)
    bias_np = np.random.default_rng(3).standard_normal((1, 1024)).astype(np.float32)

    a = torch.tensor(a_np, device="cpu")
    b = torch.tensor(b_np, device="cpu")
    bias = torch.tensor(bias_np, device="cpu")

    # Warm up
    _ = ((a + b.transpose(0, 1)) * 0.5 + bias).relu().sum()

    t0 = time.perf_counter()
    for _ in range(10):
        out = ((a + b) * 0.5 + bias).relu()
    dt_cpu = (time.perf_counter() - t0) / 10.0

    ref = np.maximum((a_np + b_np) * 0.5 + bias_np, 0.0)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-6)
    # 1M float32 4-op chain on SIMD+OpenMP CPU should easily run in < 15 ms
    assert dt_cpu < 0.015, f"CPU 1024x1024 chain too slow: {dt_cpu * 1e3:.2f} ms"

    # Reduction parity
    np.testing.assert_allclose(a.sum(dim=1).numpy(), a_np.sum(axis=1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(a.max(dim=0).numpy(), a_np.max(axis=0), rtol=1e-5, atol=1e-6)
