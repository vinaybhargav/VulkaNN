# VulkaNN Detailed Implementation Plan: `v0.1.0` $\rightarrow$ `v1.0.0` (`IMPLEMENTATION.md`)

> **Companion to [`ROADMAP.md`](ROADMAP.md):** This document breaks every minor series (`0.2` through `0.9` $\rightarrow$ `1.0.0`) into granular, shippable **`0.Y.x` point releases**, specifying the exact C++20, Slang, and Python deliverables, **heterogeneous Multi-GPU invariants**, and **mandatory test gates** required before advancing to the next point release.

---

## Global Engineering Principles & Non-Negotiable Invariants

Every `0.Y.x` point release must satisfy **all six** invariants before tagging or starting `0.Y.(x+1)`:

1. **Heterogeneous Multi-GPU Is Sacred (Core Vulkan Differentiator):**
   - Mixing GPUs across vendors and form factors (e.g., `vk:0` Intel Iris Xe / Arc integrated GPU + `vk:1` NVIDIA / AMD discrete GPU) is VulkaNN's defining strength.
   - **Strict Per-Device Isolation:** Allocators, pipeline caches, dummy buffers, staging rings, Philox RNG states, `VkQueryPool`s, and autotune configs must live per-`VulkanDeviceContext` with **zero global cross-GPU mutex locks** and explicit `device_id` match assertions.
   - **Mandatory Multi-GPU Gate:** Every `0.Y.x` release must pass single-device parity (`cpu`, `vk:0`, `vk:1`) **and** concurrent `nn.MultiGPU(model, device_ids=["all"], balance="auto")` forward + backward + gradient reduction parity.
2. **100% Khronos Slang Compute Shaders (`shaders/*.slang`):**
   - All GPU compute kernels are authored in Khronos Slang and compiled via `slangc` / `libslang` to SPIR-V (`-target spirv -profile spirv_1_5 -O3`). Zero vendor-locked assembly or pre-compiled `.spv` blobs in git.
3. **Negative-Abstraction C++20 Discipline:**
   - Abstractions must **reduce total LOC and cognitive complexity while improving speed** (no deep OOP hierarchies, no per-dispatch heap allocations, Allman brace style enforced via `.clang-format`, `-Wall -Wextra -Wpedantic -Werror`).
4. **Zero Silent Host Fallbacks & Zero Mandatory Python Dependencies (`0.2.3+`):**
   - GPU tensor ops never stage through CPU RAM behind the user's back. From `0.2.3` onward, `pyproject.toml` carries `dependencies = []`, interoperating zero-copy via the CPython Buffer Protocol and DLPack.
5. **Asynchronous Execution & Zero Unnecessary Host Stalls:**
   - No GPU op (outside `.item()`, explicit host buffer export, or `synchronize()`) may block on `vkWaitForFences` or `vkQueueWaitIdle`.
6. **Strict Release Gate (`./scripts/check.sh`):**
   - Every `0.Y.x` release adds a dedicated `tests/test_v0Yx_*.py` suite; `./scripts/check.sh` must pass with **zero warnings** (`-Werror` in C++, Slang, and Python `pytest`).

---

## Baseline: `v0.1.0` (Completed & Shipped on PyPI)

| Subsystem | Key Files | Shipped Baseline (`v0.1.0`) |
| :--- | :--- | :--- |
| **Vulkan 1.2+ Runtime** | `src/runtime/vk_context.*`, `vk_memory.*`, `vk_pipeline.*`, `vk_graph.*` | 4-slot command ring, 2-level arena + persistent `16 MiB` staging ring, 2-tier disk `VkPipelineCache`, push descriptors, float atomics, subgroup size control, `VulkanGraph` capture/replay |
| **Slang Kernel Library** | `shaders/*.slang` (38 files, 92 SPIR-V entry points) | Tiled & `CoopMat`/`CoopMat2` GEMM (`fp32`/`fp16`/`int8`/`int4`), FlashAttention-2 (fwd+bwd), Mamba S6 scan, 6-mode `Snake` family, `RoPE`, `SwiGLU`, `im2col`+depthwise `Conv2d`, `LayerNorm`/`RMSNorm`/`BatchNorm`/`GroupNorm`, fused `AdamW`/`SGD`, Philox PRNG, `scan_sort`, `[Differentiable]` ops |
| **Python API & Multi-GPU** | `vulkann/*` | Tape autograd, `autograd.Function`, `checkpoint`, `@vulkann.compile`, `amp.autocast` + `GradScaler`, EMA latency-balanced `DataParallel` (`MultiGPU`), `.safetensors` I/O, PyPI `manylinux_2_34` CI/CD (558 tests passing) |

---

## Naming Reconciliation: Historical "Phase 1–7" ≡ Shipped `v0.1.0`

The `v0.1.0` baseline was originally developed and validated under an internal
**"Phase 1–7"** milestone naming. Those phase labels survive only in historical
test filenames (`tests/test_phaseN_*.py`) and in a few test docstrings; they are
**not** part of the public release scheme and carry **no** forward-looking
meaning. From `v0.2` onward, every release and its gate uses the `0.Y.x`
point-release naming defined in this document (`tests/test_v0Yx_*.py`).

The mapping between the two schemes is one-directional and fixed — the phases
enumerate the *completed* `v0.1.0` feature surface, and `0.2.x` begins *after*
them:

| Historical Phase | Feature Area | `v0.1.0` Test File(s) |
| :--- | :--- | :--- |
| **Phase 1** | GPU core ops: pooling, embedding, fused `LayerNorm`/`RMSNorm`, fused `SGD`, Philox PRNG, dropout | `test_phase1_gpu_ops.py`, `test_correctness_regressions.py` |
| **Phase 2** | Zero-copy strided views, multi-dtype system, `fp16` GEMM, 2-level arena + staging ring | `test_phase2_views_dtypes_arena.py` |
| **Phase 3.1–3.2** | Indexing (`where`, `gather`, `scatter*`) & manipulation (`cat`, `pad`, `tril`, `flip`, `roll`) | `test_indexing_and_manip.py` |
| **Phase 3.3** | Reductions & scans (`argmax`, `cumsum`, `sort`, `topk`) | `test_scan_sort.py` |
| **Phase 3.4** | `Conv2d`/`Conv1d`/`ConvTranspose2d`, `BatchNorm`, `GroupNorm`, ResNet-18 | `test_phase3_conv_norm_resnet.py` |
| **Phase 4** | FlashAttention-2, `RoPE`, `SwiGLU`, AMP + `GradScaler`, weight-only `int4`/`int8`, `MultiGPU` ergonomics | `test_phase4_transformers_amp_quant.py` |
| **Phase 5** | Reverse-mode autograd, `@vulkann.compile` (`VulkanGraph`), cross-device parity | `test_phase5_autograd.py`, `test_phase5_graph.py`, `test_phase5_parity.py` |
| **Phase 6** | Contractions/`linalg`, `nn.init`, model zoo, `VkPipelineCache` persistence, LR schedulers, `.safetensors` | `test_phase6_contractions_linalg.py`, `test_phase6_models_init.py`, `test_phase6_modern_vulkan.py`, `test_phase6_schedulers_safetensors.py` |
| **Phase 7** | Cookbook/examples smoke (`examples/01`–`06`) | `test_phase7_cookbook_smoke.py` |

**Convention going forward:** do **not** introduce new `phaseN` labels. New work
targets a `0.Y.x` release and lands with a `tests/test_v0Yx_*.py` gate as
specified below. The historical `test_phaseN_*.py` files remain as regression
coverage for the `v0.1.0` baseline and are intentionally not renamed.

---

## Series `0.2.x` — C++20 Negative-Abstraction Refactor, Zero-Dep Core, C++20 Autograd, `vulkann.debug` & JIT Fusion

```mermaid
flowchart LR
    R21["0.2.1: SmallVec, IntrusivePtr & nanobind"] --> R22["0.2.2: Lock-Free KernelId & Crash Breadcrumbs"]
    R22 --> R23["0.2.3: TensorIterator SIMD & Zero-Dep Core"]
    R23 --> R24["0.2.4: Per-Device TLSF, BDA & VRAM Summary"]
    R24 --> R25["0.2.5: C++20 Autograd, NaN Sentinel & GradMonitor"]
    R25 --> R26["0.2.6: @compile v2 SymInt, Fusion & explain()"]
```

### `0.2.1` — `SmallVec<int64_t, 6>`, `IntrusivePtr` & `nanobind` Migration
- **Features to Implement:**
  - **`src/core/small_vec.hpp`:** 64-byte inline `SmallVec<int64_t, 6>` replacing `std::vector<int64_t>` for `NativeTensor::shape`, `strides`, `BroadcastPlan`, and view helpers in `src/tensor/views.cpp` and `tensor_internal.hpp`.
  - **`src/core/intrusive_ptr.hpp`:** Thread-safe `IntrusiveRefCounted` (`std::atomic<uint32_t>`) on `NativeTensor`, `TensorStorage`, and `VulkanBuffer`; replace `std::vector<std::shared_ptr<VulkanBuffer>>` in `dispatch(...)` with stack-allocated `std::span<VulkanBuffer *const>`.
  - **`src/bindings.cpp` (`pybind11` $\rightarrow$ `nanobind`):** Migrate module bindings to `nanobind` with intrusive lifetime sharing (`nb::intrusive_ptr`), cutting `.so` binary size by ~65% and Python-to-C++ call overhead by 3–4$\times$.
- **Multi-GPU Invariant:**
  - `IntrusiveRefCounted` uses `memory_order_acq_rel` decrement so tensors and buffers shared or cloned across concurrent `vk:0` and `vk:1` `MultiGPU` threads never race on destruction.
- **Release Gate (`tests/test_v021_intrusive_smallvec.py`):**
  - Zero host heap allocations during 10,000 chained $\le 6$D `transpose`/`permute`/`reshape`/`slice`/`expand` views; median view latency **`< 2.0 us`** on `cpu`, `vk:0`, `vk:1`.
  - Concurrent 4-thread `[vk:0, vk:1]` view + clone + `DataParallel` stress test (2,000 steps) passes leak-free; full `./scripts/check.sh` green.

---

### `0.2.2` — Shared C++/Slang `kernel_params.h`, Lock-Free Per-Device `KernelId` & Safe Prologue
- **Features to Implement:**
  - **`shaders/kernel_params.h`:** Single shared header `#include`d by both C++ and `shaders/*.slang` defining all push-constant structs (deleting 70+ inline anonymous `struct { ... } pc` blocks across `src/tensor/*.cpp`).
  - **Per-Device Lock-Free `KernelId` Table (`src/runtime/vk_pipeline.*`):** Replace global `cache_mutex` + `std::unordered_map<std::string, ...>` with `enum class KernelId : uint16_t` indexing a flat `std::array<OncePipelineSlot, kNumKernels>` owned directly inside each `VulkanDeviceContext` (`std::call_once` per slot). Switch `save_pipeline_cache` to dirty-flag flush on shutdown/sync instead of 92 synchronous disk rewrites at startup.
  - **`prepare_f32_dense(...)` & Per-Device `dummy_buffer`:** Allocate one read-only 64-byte zero `dummy_buffer` per `VulkanDeviceContext` automatically bound whenever an optional `const NativeTensor *` is `nullptr` (eliminating `out->gpu_buf()` read/write aliasing). Replace 70+ copy-pasted cast+contiguous recursion prologues with `prepare_f32_dense(...)` + single-pass strided dtype cast.
  - **Command-Buffer Crash Breadcrumbs & `warn_on_sync()` (`src/runtime/vk_debug.*`):** Optional debug mode writing 4-byte `vkCmdFillBuffer` `seq_id` breadcrumbs into a host-coherent per-device ring before/after each dispatch + `VK_EXT_device_fault` query so `VK_ERROR_DEVICE_LOST` reports the exact Slang `KernelId`, tensor shapes, and Python call site; add `vulkann.debug.warn_on_sync()` context manager to warn/raise on accidental mid-step GPU$\rightarrow$CPU blocking syncs (`.item()`, `.tolist()`, `bool(tensor)`).
- **Multi-GPU Invariant:**
  - Eliminates the global `VulkanPipelineManager::cache_mutex` so `vk:0` and `vk:1` compile and record dispatches simultaneously with **0% cross-device lock contention**; `ctx->launch(...)` asserts every non-null tensor's `device_id == ctx->device_id`, and crash breadcrumb rings are isolated per `VulkanDeviceContext`.
- **Release Gate (`tests/test_v022_lockfree_dispatch.py`):**
  - `src/tensor/` net LOC reduced by **$\ge 1,200$ lines**.
  - Parallel `[vk:0, vk:1]` 10,000-dispatch microbenchmark achieves linear thread scaling with zero cross-device mutex waits.
  - `VK_LAYER_KHRONOS_validation` passes with zero read/write descriptor aliasing warnings on optional-bias layers (`Linear`, `Conv2d`, `LayerNorm`), and `warn_on_sync()` + per-device breadcrumb attribution pass across `[vk:0, vk:1]`.

---

### `0.2.3` — Unified `TensorIterator`, Hoisted SIMD/OpenMP CPU Backend & Zero-Dependency Core
- **Features to Implement:**
  - **`src/tensor/tensor_iterator.hpp`:** Dimension-coalescing strided iterator collapsing contiguous dimensions into 1D spans and partitioning outer loops across OpenMP threads for `numel >= 16384`.
  - **Hoisted SIMD CPU Kernels:** Move `switch (op_type)` outside loops across `elementwise.cpp`, `reductions.cpp`, `indexing.cpp`, and `manip.cpp` so `-O3 -march=native` auto-vectorizes CPU math to `AVX2` / `AVX-512` / `NEON` (deleting ~1,250 lines of scalar odometer loops).
  - **Zero-Dependency Python Core (`dependencies = []`):** Implement CPython Buffer Protocol (`__buffer__` / `memoryview`, PEP 688) and DLPack (`__dlpack__`, `__dlpack_device__`, `vulkann.from_dlpack`) in `src/bindings.cpp`; parse Python scalars, nested `list`s, `bytes`, `bytearray`, `array.array`, and `mmap` directly in C++20. Remove `numpy` from `[project.dependencies]` in `pyproject.toml` (keeping `.numpy()` as an optional zero-copy bridge when NumPy is installed).
- **Multi-GPU Invariant:**
  - `DataLoader` and `MultiGPU` scatter/gather slice raw Buffer-Protocol / DLPack / `Tensor` batches directly through each GPU's persistent mapped staging ring onto `vk:0` and `vk:1` without touching NumPy.
- **Release Gate (`tests/test_v023_zerodep_simd.py`):**
  - Fresh virtualenv **with `numpy` uninstalled** runs `examples/01`–`06` and `MultiGPU(['all'])` training cleanly.
  - CPU `[1024, 1024]` elementwise & reduction ops run **$\ge 8\times$ faster** than `v0.1.0`.
  - Zero-copy `memoryview(cpu_tensor)` and `from_dlpack` roundtrips verified for all dtypes.

---

### `0.2.4` — Per-Device `TLSF` Bitmap Arena & Vulkan 1.2 Buffer Device Address (`BDA`)
- **Features to Implement:**
  - **Per-Device `TLSF` Sub-Allocator (`src/runtime/vk_memory.*`):** Move `DevicePool` into `VulkanDeviceContext` (deleting global `pool_mutex`) and replace `std::map`/`std::set` Red-Black trees + bucket free-lists with a single $O(1)$ C++20 `<bit>` (`std::bit_width`, `std::countr_zero`) Two-Level Segregated Fit (`TLSF`) allocator.
  - **Buffer Device Address (`BDA`) Push-Constant Pointers:** Enable `VK_KHR_buffer_device_address` on supported Vulkan 1.2+ devices; pass `uint64_t gpu_ptr = base_addr + arena_offset + storage_offset * itemsize` directly in Push Constants (bypassing descriptor sets and manual `offsetA`/`offsetB` arithmetic), retaining `VK_KHR_push_descriptor` fallback for older mobile drivers.
  - **`TLSF` Call-Site VRAM Attribution (`vulkann.vulkan.memory_summary()` / `memory_snapshot()`):** Optional zero-lock metadata tag on each `TLSF` block recording module scope (`model.encoder.block2`) and Python file/line provenance to pinpoint VRAM leaks and peak activation spikes per GPU, paired with rich tensor shape/stride/device mismatch error formatting.
- **Multi-GPU Invariant:**
  - Each GPU (`vk:0` UMA iGPU vs. `vk:1` dedicated VRAM dGPU) manages its own lock-isolated `TLSF` slabs sized to its own `preferred_arena_slab_bytes()`, tracks independent `memory_summary(device)` tables, and independently selects `BDA` vs. push-descriptor per device capability! (e.g., `vk:1` can use `BDA` even if `vk:0` fell back to push descriptors.)
- **Release Gate (`tests/test_v024_tlsf_bda.py`):**
  - Sub-allocation + coalescing latency **`< 150 ns`** with **0 CPU heap `malloc`s** after slab warmup.
  - Passing a `vk:0` tensor to a `vk:1` kernel raises an immediate, actionable host `RuntimeError` before `vkCmdPushConstants`; `memory_summary("vk:0")` vs. `memory_summary("vk:1")` accurately attributes a deliberate retained-tensor leak to its exact Python line.
  - 1,000-step heterogeneous `[vk:0, vk:1]` `MultiGPU` Transformer training shows zero arena fragmentation growth.

---

### `0.2.5` — Zero-GIL C++20 Reverse-Mode Autograd Engine & `vulkann.debug` Training Doctor (`src/autograd/`)
- **Features to Implement:**
  - **`src/autograd/engine.*` & `node.hpp`:** C++20 `AutogradMeta`, `Node`, `Edge`, `SavedTensor` (enforcing `TensorStorage::version` in-place mutation checks), topological dependency counter, and ready-queue executor running entirely without the Python GIL.
  - **C++ Backward Nodes:** Port core backward closures (`AccumulateGrad`, `MatmulBackward`, `LinearBackward`, `ElementwiseBackward`, `ViewBackward`, `Conv2dBackward`, `NormBackward`, `FlashAttentionBackward`, `CrossDeviceCopyBackward`) to C++20 while providing `PyFunctionNode` (acquiring GIL only when invoking user custom `vulkann.autograd.Function.backward`).
  - **Zero-Stall GPU `NaN`/`Inf` Sentinel (`vulkann.debug.detect_anomaly`):** Compile-time Slang specialization constant `kCheckNumerics` (`false` = zero instructions); when active, kernels atomically write `(op_id, kernel_id, thread_idx, bad_bits)` into a 64B host-coherent per-device sentinel buffer (**zero mid-step GPU sync stalls**), paired with forward Python stack-trace provenance stored on `Node` to report both the failing backward op and the exact forward Python line that created it.
  - **Training Health Doctor & Cross-Device Parity (`vulkann.debug`):** `GradMonitor` (detecting detached/unused `requires_grad=True` parameters with `grad=None`, fused GPU $\|\Delta W\| / \|W\|$ update ratios, `fp16` underflow %, and `Snake`/`GDN` activation saturation), `overfit_single_batch()`, and **`compare_devices(model, x, devices=["vk:0", "vk:1"])`** (layer-by-layer forward + backward max-abs/cosine/ULP divergence table) + `MultiGPU` replica parameter-hash drift check.
- **Multi-GPU Invariant:**
  - **Per-Device Worker Queues in `Engine::execute`:** Just like PyTorch's multi-GPU autograd engine, each `device_id` (`cpu`, `vk:0`, `vk:1`, ...) has a dedicated C++ worker thread in the autograd engine! When `loss.backward()` runs on a `MultiGPU` output (or cross-GPU model), backward ops on `vk:0` and `vk:1` execute **truly in parallel in C++** with zero GIL serialization (each writing to its own per-device `NaN` sentinel buffer), followed by overlapped DMA `all_reduce` into master parameters.
- **Release Gate (`tests/test_v025_cpp_autograd.py`):**
  - Per-node autograd engine overhead **`< 1.0 us`** (3–5$\times$ faster than Python tape).
  - `detect_anomaly()` catches an injected `0.0 / 0.0` backward gradient on `vk:1` during `MultiGPU` execution without mid-step host stalls and reports the exact forward Python line; `GradMonitor` flags a deliberately detached layer; `compare_devices(["vk:0", "vk:1"])` pinpoints an injected layer perturbation.
  - All `gradcheck`, `retain_graph`, higher-order `autograd.grad`, `checkpoint`, version-counter, custom `autograd.Function`, and heterogeneous `[vk:0, vk:1]` `MultiGPU` gradient parity tests pass (`rtol=1e-4, atol=1e-5`).

---

### `0.2.6` — `@vulkann.compile` v2: Symbolic Shapes (`SymInt`), `libslang` Fusion, Liveness & `explain()`
- **Features to Implement:**
  - **Symbolic Shape Graph IR (`src/compiler/` & `vulkann/compile/`):** Trace operations with symbolic dimensions (`SymInt` for batch `B` and sequence/spatial sizes `S, H, W`) so variable-length batches do not trigger graph recaptures.
  - **In-Process `libslang` Pointwise & Reduction Fusion:** Fuse chains of unary/binary ops, casts, broadcasts, and row reductions into single `[Differentiable]` Slang kernels compiled via `libslang` and cached by subgraph hash in `~/.cache/vulkann/jit/`.
  - **Static Buffer Liveness Aliasing & `vulkann.compile.explain(fn)`:** Interval-coloring pass over intermediate graph tensors to alias non-overlapping lifetimes inside a dedicated graph workspace slab, plus `vulkann.compile.explain(fn)` dumping graph-break reasons (with file/line), generated fused Slang source code, and workspace buffer-aliasing savings.
- **Multi-GPU Invariant:**
  - Seamless `vulkann.compile(model.multi_gpu(["all"], balance="auto"))` (and `nn.MultiGPU(vulkann.compile(model))`): when the closed-loop EMA latency balancer shifts batch splits `(B_0, B_1)` between `vk:0` and `vk:1` (e.g., `40/24` $\rightarrow$ `44/20`), `SymInt` dispatches the **already-compiled** fused SPIR-V kernels on both GPUs with **zero recompilation stalls**!
- **Release Gate (`tests/test_v026_compile_fusion.py`):**
  - Variable sequence lengths (`S` swept across 20 distinct values) trigger **1** compilation and **0** recompiles.
  - Encoder-decoder step achieves **$\ge 1.8\times$ wall-clock speedup** and **$\ge 25\%$ lower peak VRAM** vs. eager mode.
  - Compiled `MultiGPU(["all"], balance="auto")` matches eager single-GPU parameter updates across 50 dynamic-rebalancing steps on `[vk:0, vk:1]`.

---

## Series `0.3.x` — `@vulkann.slang_kernel` DSL ("Triton for Vulkan")

### `0.3.1` — `@vulkann.slang_kernel` Forward JIT, Reflection Binding & `kernel.inspect()`
- **Features:** Python decorator compiling inline Slang strings or `.slang` files via `libslang`, using Slang's reflection API (`ProgramLayout`) to auto-bind `Tensor` `BDA` pointers/storage buffers, strides, push-constant scalars, workgroup sizes, and `groupshared` memory; persistent per-device disk cache; **`kernel.inspect(device)`** querying `VK_KHR_pipeline_executable_properties` to report VGPR/SGPR register count, scratch spills, subgroup size, and shared-memory occupancy per GPU.
- **Multi-GPU Invariant:** Kernel compilation and pipeline handles are keyed by `(kernel_hash, device_id)` so calling a `@slang_kernel` inside a `MultiGPU` forward pass compiles and dispatches concurrently on `vk:0` (Intel) and `vk:1` (NVIDIA/AMD) respecting each device's subgroup/capability profile.
- **Release Gate (`tests/test_v031_slang_kernel_fwd.py`):** Custom fused vector-add, custom RoPE, and tiled 2D stencil written in inline Python Slang match reference outputs and report valid `kernel.inspect()` pipeline stats on `vk:0`, `vk:1`, and concurrent `MultiGPU(['all'])`.

### `0.3.2` — Automatic `[Differentiable]` Forward + `bwd_diff` Backward Autograd Integration
- **Features:** Detect `[Differentiable]` Slang kernels, auto-emit `bwd_diff` SPIR-V entry points for all floating-point `Tensor` inputs, manage saved forward tensors in C++20 `AutogradEngine`, and support optional user-supplied custom backward Slang entry points.
- **Multi-GPU Invariant:** Auto-generated Slang backward kernels execute in parallel across `[vk:0, vk:1]` C++ autograd worker queues and integrate with `MultiGPU` parameter gradient reduction.
- **Release Gate (`tests/test_v032_slang_kernel_autodiff.py`):** Custom `[Differentiable]` periodic activation and custom Huber/Charbonnier loss written in $\le 25$ lines of Python+Slang pass finite-difference `gradcheck` on `vk:0`, `vk:1`, and `MultiGPU(['all'])`.

### `0.3.3` — `@vulkann.autotune` Per-Device Hardware Timestamp Sweeper
- **Features:** `@vulkann.autotune(configs=[...], key=[...])` benchmarking candidate tile sizes, `numthreads`, and subgroup sizes via `VkQueryPool` GPU timestamps and caching winners in `~/.cache/vulkann/autotune.json`.
- **Multi-GPU Invariant:** Autotunes **independently per physical GPU `(vendor_id, device_id)`**—so in a heterogeneous `[vk:0, vk:1]` machine, `vk:0` (Intel Iris Xe) selects e.g. `tile=32x32` while `vk:1` (NVIDIA dGPU) selects `tile=128x64` simultaneously!
- **Release Gate (`tests/test_v033_autotune.py`):** Custom tiled matmul/conv `@slang_kernel` autotunes distinct optimal configs on `vk:0` vs. `vk:1` and persists cache hits across process restarts with `< 1 us` lookup latency.

---

## Series `0.4.x` — `vulkann.signal`, `vulkann.fft`, Wavelets, GPU `linalg` & Extended Dtypes

### `0.4.1` — Native `complex64`/`complex32` & Pure Slang 1D/2D/3D `FFT` / `STFT` / `iSTFT`
- **Features:** Native `complex64` & `complex32` `ScalarType`s (`real`, `imag`, `abs`, `angle`, `polar`, `conj`, `view_as_real`/`complex`); shared-memory Stockham radix-2/4/8 + Bluestein arbitrary-length Slang kernels (`shaders/fft.slang`) for `fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `rfft2`, `irfft2`, `stft`, and COLA `istft` (Hann, Hamming, Blackman, Kaiser, Vorbis windows) with full C++20 autograd.
- **Multi-GPU Invariant:** Zero `.numpy()` host transfers; `MultiGPU(['all'])` splits batched audio/image tensors across `[vk:0, vk:1]` and executes complex FFT + inverse FFT + spectral gradients natively on both GPUs.
- **Release Gate (`tests/test_v041_gpu_fft_stft.py`):** `ifft(fft(x))` and `istft(stft(x))` reconstruction error `< 1e-5` across prime and power-of-two lengths; `gradcheck` and `[vk:0, vk:1]` `MultiGPU` spectral model training pass 100%.

### `0.4.2` — Differentiable `DCT`/`IDCT`, `MDCT`/`IMDCT` & 1D/2D/3D Lifting Wavelets (`DWT`/`IDWT`)
- **Features:** Slang `DCT-II` / `DCT-III (IDCT)` & `DST` (1D + tiled `8x8`/`16x16`/`32x32` 2D block kernels for video frequency priors), windowed TDAC `MDCT` / `IMDCT` (for audio codecs), and 1D/2D/3D `DWT` / `IDWT` supporting Haar, Daubechies (`db2`–`db8`), and **CDF 9/7 & LeGall 5/3 lifting wavelets** (`shaders/dct_wavelet.slang`).
- **Multi-GPU Invariant:** Identical subband energy conservation and analytical adjoint gradients across `cpu`, `vk:0`, `vk:1`, and concurrent `MultiGPU(['all'])`.
- **Release Gate (`tests/test_v042_dct_mdct_wavelets.py`):** Perfect reconstruction (`idct(dct(x))`, `imdct(mdct(x))`, `idwt(dwt(x))`) within `< 1e-5` (and bit-exact integer roundtrip for LeGall 5/3); full `gradcheck` and `MultiGPU` parity pass.

### `0.4.3` — Differentiable DSP (`vulkann.signal`) & Polyphase Kaiser-Sinc Resampling
- **Features:** Anti-aliased 1D polyphase Kaiser-sinc audio resampler, 2D anti-aliased Lanczos/bicubic pyramid resize (for multi-scale video codecs and alias-free `SnakeBeta`), `fftconvolve`, differentiable biquad/FIR filters, Hilbert analytic envelope/phase, Constant-Q Transform (`cqt`), and Mel/Bark/ERB filterbanks.
- **Multi-GPU Invariant:** Filterbank/sinc tables cached lazily per `device_id` so multi-GPU audio/video pipelines never copy filter kernels across PCIe per step.
- **Release Gate (`tests/test_v043_signal_dsp.py`):** Stopband alias attenuation $\ge 60\text{ dB}$ on chirp signals; `gradcheck` and `[vk:0, vk:1]` `MultiGPU` training with `Resample + SnakeBeta` pass cleanly.

### `0.4.4` — Pure Slang Batched `linalg` Decompositions & Native `bfloat16` / `int8` / `fp8`
- **Features:** Slang batched GPU `cholesky`, `triangular_solve`, `lu_factor`/`solve`, `inv`, Householder `qr`, and Jacobi/bidiagonal `svd` & `eigh` (`shaders/linalg.slang`, deleting the last `.cpu().numpy()` calls in `vulkann/linalg.py`); native GPU `bfloat16` (`VK_KHR_shader_bfloat16` + packed `uint16` fallback), signed `int8`, and `float8_e4m3fn`/`e5m2`.
- **Multi-GPU Invariant:** Asymmetric hardware dtype support in `MultiGPU(['all'])`: if `vk:1` accelerates native `bf16`/`fp8` instructions while `vk:0` uses Slang packed `uint16`/`uint8` math, `MultiGPU` runs both seamlessly and reduces master gradients in `fp32`/`bf16` without error.
- **Release Gate (`tests/test_v044_gpu_linalg_dtypes.py`):** Repo-wide audit confirms **0 `.numpy()` calls** inside `vulkann/`; batched `linalg` decompositions + `bf16`/`fp8`/`int8` ops pass numerical parity and `MultiGPU(['all'])` tests on `[vk:0, vk:1]`.

---

## Series `0.5.x` — `vulkann.codec`: Neural Video, Audio & Signal Compression Suite

```mermaid
flowchart LR
    R51["0.5.1: Causal Conv3d, GDN & check_causality"] --> R52["0.5.2: Flow Warp, DeformConv2d & 3D Swin/Mamba"]
    R52 --> R53["0.5.3: Hyperpriors, RVQ, FSQ & Variable-Rate"]
    R53 --> R54["0.5.4: MNW Coder, rANS & EntropyAuditor"]
    R54 --> R55["0.5.5: MS-SSIM, Color/Audio Losses & Vulkan Video"]
```

### `0.5.1` — Spatiotemporal Convolutions, Sub-Pixel Shuffle, `GDN` / `IGDN` & `check_causality()`
- **Features:** `Conv3d`, `ConvTranspose3d`, **Causal `Conv3d`** (zero future-frame leakage for streaming codecs), `(2+1)D` factorized blocks, `PixelShuffle` / `PixelUnshuffle` (`DepthToSpace` / `SpaceToDepth`), 3D `VoxelShuffle`, fused Slang **Generalized Divisive Normalization (`nn.GDN` / `nn.IGDN`)** (`shaders/gdn.slang`), and **`vulkann.debug.codec.check_causality(model, input_shape, time_dim)`** (GPU future-perturbation tester verifying streaming audio/video models leak strictly `0.0` information from $t > t_0$ into $t \le t_0$).
- **Multi-GPU Invariant:** Workspace-bounded 3D `im2col`/tiled GEMM scales chunk sizes per GPU's `max_workspace_bytes()` so a 2 GB `vk:1` and 16 GB `vk:0` process asymmetric video batch shards concurrently without OOM.
- **Release Gate (`tests/test_v051_conv3d_gdn.py`):** `check_causality()` passes on `CausalConv3d` stacks and immediately flags deliberate non-causal padding/norm leaks on `[vk:0, vk:1]`; `gradcheck` and `[vk:0, vk:1]` `MultiGPU` 3D autoencoder training pass.

### `0.5.2` — Optical Flow Warping, Scale-Space Flow, `DeformConv2d` & Spatiotemporal Context
- **Features:** Fused 2D/3D `F.grid_sample` (bilinear & bicubic, race-free backward `d_input`/`d_flow` in `shaders/warp.slang`), trilinear **Scale-Space Flow** warping (`F.scale_space_warp`), Slang **Modulated Deformable Conv2d (`ops.deform_conv2d` / DCNv2)**, 2D/3D Shifted-Window Attention (Swin), `ssm_scan_2d`/`3d`, and trainable `SpyNet` / `RAFT-Lite` pyramid flow modules (`vulkann.codec.flow`).
- **Multi-GPU Invariant:** Multi-frame P-frame clips split across `[vk:0, vk:1]` run flow estimation + deformable feature warping + Swin/Mamba context concurrently under `MultiGPU(['all'])`.
- **Release Gate (`tests/test_v052_flow_warp_dcn.py`):** Analytical vs. finite-difference `gradcheck` on `grid_sample` (bilinear/bicubic), `scale_space_warp`, and `deform_conv2d` across `cpu`, `vk:0`, `vk:1`; `MultiGPU` P-frame alignment step converges cleanly.

### `0.5.3` — Variational Entropy Priors, `RVQ` / `FSQ` / `LFQ` & Variable-Rate Conditioning
- **Features:** `nn.EntropyBottleneck` (uniform noise relaxation + STE rounding + quantized CDF export), `nn.GaussianConditional` & `nn.LaplaceConditional` (with dual-checkerboard & channel-autoregressive context helpers), $\lambda$-modulated Gain-Unit / AdaLN variable-bitrate layers, `nn.VQEmbedding`, **`nn.ResidualVQ` (RVQ)** (quantizer dropout + EMA updates + dead-code revival), **`nn.FiniteScalarQuantization` (FSQ)**, and **`nn.LookupFreeQuantization` (LFQ)**.
- **Multi-GPU Invariant:** In `MultiGPU` training, `ResidualVQ` / `VQEmbedding` cluster counts and codebook sums automatically **all-reduce across `[vk:0, vk:1]`** before updating EMA centroids and reviving dead codes—preventing codebook divergence across GPUs!
- **Release Gate (`tests/test_v053_entropy_quantizers.py`):** `EntropyBottleneck`, `GaussianConditional`, `FSQ`, `LFQ`, and multi-GPU synchronized `ResidualVQ` pass rate-distortion convergence and replica-identical codebook verification across `[vk:0, vk:1]`.

### `0.5.4` — Moffat–Neal–Witten (MNW) Arithmetic Coders, `MNWArithmeticLoss`, `rANS` & `EntropyAuditor`
- **Features:**
  - **Moffat–Neal–Witten (MNW) Arithmetic & Carryless Range Coders (`shaders/arithmetic_mnw.slang` + C++ AVX2/NEON):** Primary low-overhead FIFO forward-streaming 32/64-bit integer coder (2–4 byte termination per slice; tile/row-sliced parallel GPU & SIMD execution for 100+ fps 1080p/4K coding and on-the-fly adaptive CDFs).
  - **Differentiable `nn.MNWArithmeticLoss`:** Straight-Through Estimator over finite-precision MNW integer cumulative frequency tables ($c_s \ge 1, \sum c_s = 2^B$) and interval-truncation bit cost.
  - **GPU Interleaved `rANS` (`shaders/rans.slang`):** Optional multi-lane ANS coder alongside MNW for large bulk static-table payloads.
  - **Codec Bitstream & Latent Debugger (`vulkann.debug.codec.EntropyAuditor`):** Pre-flight bit-for-bit CDF parity checker between encoder (`vk:0`) and decoder (`vk:1`) prior to MNW/`rANS` decoding (pinpointing the first diverging symbol/index instead of decoding garbage), out-of-tail symbol escape counter, spatial **bits-per-pixel (`bpp`) heatmap** generator per video frame, and `RVQ`/`VQ` codebook perplexity & dead-code % tracker.
- **Multi-GPU Invariant:** **Cross-Vendor Bitstream Portability:** Bitstreams encoded on `vk:0` (Intel) must decode bit-for-bit identically on `vk:1` (NVIDIA/AMD) and `cpu`, and concurrent multi-GPU batch encoding distributes independent frames/tiles across `[vk:0, vk:1]`.
- **Release Gate (`tests/test_v054_mnw_rans_coders.py`):** 100% bit-exact cross-device encode/decode matrix (`cpu` $\leftrightarrow$ `vk:0` $\leftrightarrow$ `vk:1`) across 1,000 random & skewed hyperprior distributions; `MNWArithmeticLoss` matches actual MNW bitstream byte length within `< 0.2%`; `EntropyAuditor` catches an injected 1-count CDF mismatch between `vk:0` and `vk:1` with exact coordinates.

### `0.5.5` — Perceptual Audio/Video Loss Suite & Zero-Copy Vulkan Video Interop
- **Features:**
  - **Video/Image Losses:** Fused Slang `SSIM` & `MS-SSIM` (`shaders/ssim.slang`), differentiable RGB $\leftrightarrow$ YCbCr (BT.601/709/2020) / YUV 4:2:0 / **Oklab**, 2D FFT/DWT focal frequency loss, lightweight native LPIPS/DISTS, and 2D/3D Spatiotemporal PatchGAN discriminators (Hinge/Relativistic + R1 penalty).
  - **Audio/Signal Losses:** `MultiResolutionSTFTLoss`, Multi-Scale Mel Loss, Phase/Group-Delay loss, MPD/MRD discriminators, and `SI-SDR`.
  - **Vulkan Video & Display Interop:** Zero-copy `VkImage` (`NV12`, `YUV420p`, `P010` 10-bit) $\leftrightarrow$ `Tensor` import/export (`VK_KHR_video_decode_queue` / `VkSwapchainKHR`).
- **Multi-GPU Invariant:** Perceptual loss modules (`MS-SSIM`, `LPIPS`, `MultiResolutionSTFTLoss`) replicate buffer-safely across `MultiGPU(['all'])` without host transfers; multi-GPU video pipeline supports decoding on iGPU (`vk:0`) and running heavy neural enhancement/encoding on dGPU (`vk:1`).
- **Release Gate (`tests/test_v055_perceptual_video_codec.py`):** End-to-end variable-rate P-frame neural video codec (`Flow + Deformable Context + Hyperprior + MNW Coder + MS-SSIM/Oklab loss`) trains across `[vk:0, vk:1]` via `MultiGPU(['all'])` and decodes 720p/1080p frames at $\ge 30\text{ fps}$.

---

## Series `0.6.x` — PEFT (`QLoRA`), Deterministic Integer QAT & Fast Generative Inference

### `0.6.1` — `vulkann.peft` (`LoRA`, `QLoRA`, `DoRA`) for `Linear` & `Conv2d`/`Conv3d`
- **Features:** Native low-rank adapters over frozen `NF4` / `Int4` / `Int8` quantized base weights for Transformers, Diffusion/DiT, and per-clip adaptive video codecs.
- **Multi-GPU Invariant:** `nn.MultiGPU` inspects `requires_grad` so frozen 4-bit base weights replicate **once** at init while per-step broadcast & `all_reduce` transfer **only** the tiny trainable LoRA adapter tensors (~99% reduction in cross-GPU PCIe traffic!).
- **Release Gate (`tests/test_v061_peft_qlora.py`):** QLoRA fine-tuning on `[vk:0, vk:1]` matches single-GPU gradients while transferring `< 2%` of full-model parameter bytes per step.

### `0.6.2` — Deterministic Integer QAT (`LSQ`) & `VK_KHR_shader_integer_dot_product` (`dp4a`)
- **Features:** `vulkann.quantization.qat` (`FakeQuantize`, Learned Step-Size Quantization `LSQ`, per-channel/group scales) + hardware integer dot-product Slang kernels (`W8A8` and `W4A8` via `dp4a` / `SDOT`).
- **Multi-GPU Invariant:** **100% Cross-Vendor Bit-Exact Integer Priors:** Running a `W8A8` quantized hyperprior / autoregressive context model on `vk:0` (Intel), `vk:1` (NVIDIA/AMD), and `cpu` produces **bit-identical** `int32` accumulators and MNW CDF tables—eliminating cross-GPU entropy coder desynchronization forever!
- **Release Gate (`tests/test_v062_deterministic_int8.py`):** Zero bit difference (`max_abs_diff == 0`) on `W8A8` linear/conv outputs across `cpu`, `vk:0`, and `vk:1`; QAT-trained codec encodes on `vk:1` and decodes losslessly on `vk:0`.

### `0.6.3` — Paged KV-Cache, Split-K FlashDecoding, GPU Sampling & GGUF/AWQ/GPTQ Loaders
- **Features:** Paged KV-Cache (`fp16`/`int8`/`fp8`), Split-K `shaders/flash_decoding.slang` for `S_q = 1` autoregressive generation, fused on-GPU `top_k`/`top_p`/`min_p`/repetition-penalty sampler, speculative decoding helper, and direct GGUF / AWQ / GPTQ checkpoint loaders.
- **Multi-GPU Invariant:** Supports both multi-stream batch serving across `[vk:0, vk:1]` and tensor-parallel head sharding across heterogeneous GPUs.
- **Release Gate (`tests/test_v063_paged_kv_inference.py`):** Paged FlashDecoding matches full-sequence FlashAttention within `1e-3`; `Int4` token generation achieves $\ge 80\%$ of device memory-bandwidth Roofline on `vk:0` and `vk:1`.

---

## Series `0.7.x` — Memory-Sharded, Pipeline & Heterogeneous Distributed Training

### `0.7.1` — Heterogeneous `nn.PipelineParallel` (1F1B Asymmetric Layer Partitioning)
- **Features:** Partition `nn.Sequential` / stage graphs across GPUs proportional to each device's **free VRAM and measured step latency** (e.g., placing heavy 3D decoder/PatchGAN stages on larger GPU and motion/hyperprior stages on secondary GPU) with 1F1B micro-batch scheduling overlapped on `VK_QUEUE_TRANSFER_BIT` timeline semaphores.
- **Multi-GPU Invariant:** Directly unlocks multi-GPU training for models **larger than the smallest GPU's VRAM** across heterogeneous `[vk:0, vk:1]` setups.
- **Release Gate (`tests/test_v071_pipeline_parallel.py`):** 1F1B `PipelineParallel` across `[vk:0, vk:1]` produces mathematically identical parameter updates (`rtol=1e-4`) to single-device execution with bubble overhead `< 20%` at 8 micro-batches.

### `0.7.2` — ZeRO-1 / ZeRO-2 Sharding (`fsdp`) & Unified-Memory Host Offload (`Zero-Offload`)
- **Features:** Shard optimizer states (`AdamW` `exp_avg`/`exp_avg_sq`) and gradients across `[vk:0, vk:1]`, plus optional async offload to pinned host RAM or zero-copy `DEVICE_LOCAL | HOST_VISIBLE` unified memory (iGPUs / ReBAR / Apple Silicon).
- **Multi-GPU Invariant:** Proportional shard sizing so a 2 GB `vk:1` holds a smaller optimizer shard than a 16 GB `vk:0` while keeping full compute utilization on both GPUs.
- **Release Gate (`tests/test_v072_zero_sharding_offload.py`):** Train a multi-frame HD video codec / Transformer exceeding single-GPU VRAM by $2.5\times$ across `[vk:0, vk:1]` + host offload with zero OOM and bit-matched convergence.

### `0.7.3` — Vendor-Agnostic Multi-Node Collectives (`vulkann.distributed`)
- **Features:** Zero-NCCL C++20 collective engine (`all_reduce`, `all_gather`, `reduce_scatter`, `broadcast`) over POSIX shared memory, TCP/IP, and optional RDMA, pipelined directly into Vulkan persistent staging rings across multi-machine heterogeneous clusters.
- **Multi-GPU Invariant:** Works across mixed-OS, mixed-vendor LAN nodes (e.g., Node A with AMD + Intel GPUs training together with Node B with NVIDIA GPUs!).
- **Release Gate (`tests/test_v073_distributed_collectives.py`):** 2-process multi-GPU collective & distributed training test passes numerical parity and fault/timeout recovery.

---

## Series `0.8.x` — Universal Cross-Platform Wheels & Standalone C++20 `libvulkann` SDK

### `0.8.1` — Windows (`x64` / `ARM64`) & Linux `aarch64` Binary Wheels
- **Features:** MSVC/Clang Windows build + CI wheels (`win_amd64`, `win_arm64`) and Linux ARM64 wheels (`manylinux_2_34_aarch64` for Jetson, Raspberry Pi 5, Rockchip/Mali).
- **Multi-GPU Invariant:** Verified on Windows hybrid laptops (Intel/AMD iGPU + NVIDIA/AMD dGPU) via `DXGI`/Vulkan physical-device enumeration.
- **Release Gate (`tests/test_v081_cross_arch.py`):** Windows and Linux `aarch64` wheels build in CI and pass core single- and multi-GPU test suites.

### `0.8.2` — macOS Apple Silicon (`MoltenVK`) Wheels & Unified-Memory Fast Path
- **Features:** `macosx_11_0_arm64` wheels bundling `MoltenVK` (`Vulkan -> Metal`) with automatic zero-copy unified-memory tensor storage (bypassing staging rings when `HOST_VISIBLE | DEVICE_LOCAL` covers full RAM).
- **Multi-GPU Invariant:** Preserves identical `MultiGPU` / device API semantics on single- and multi-die Apple Silicon / external GPU configurations.
- **Release Gate (`tests/test_v082_macos_moltenvk.py`):** macOS ARM64 CI wheel builds and passes full `pytest` suite including FlashAttention-2, Mamba, Snake, FFT, and MNW/rANS codecs.

### `0.8.3` — Standalone Zero-Python C/C++20 `libvulkann` SDK & `.vknn` Archive
- **Features:** Serialize `@vulkann.compile`d graphs + quantized/float weights into `.vknn` bundles; ship `< 5 MB` zero-Python C (`vulkann_c.h`) and C++20 (`libvulkann`) runtime supporting external `VkInstance`/`VkDevice`/`VkBuffer`/`VkImage` injection for FFmpeg/GStreamer plugins, mobile apps, and Vulkan game engines.
- **Multi-GPU Invariant:** C/C++ `libvulkann` exposes full multi-device enumeration and concurrent multi-GPU pipeline/stream execution without Python.
- **Release Gate (`tests/test_v083_libvulkann_cpp.py`):** Standalone C++20 test binary loads an exported `.vknn` neural video/audio decoder, runs on `vk:0` and `vk:1`, and matches Python outputs bit-for-bit.

---

## Series `0.9.x` — Hub, Perfetto Multi-GPU Profiler & Production Hardening

### `0.9.1` — Zero-Dependency `vulkann.hub` Reference Architectures & Weight Loaders
- **Features:** Clean, single-file reference implementations + direct `.safetensors` key-mappers for `DCVC-Lite` (video codec), `DAC-Audio` (audio codec), `RAFT-Lite` (optical flow), `ConvNeXt`, `Swin`, `Whisper`, `LLaMA`/`Qwen`, and `DiT`.
- **Multi-GPU Invariant:** Every reference architecture in `vulkann.models` is tested out-of-the-box with both `model.multi_gpu(['all'])` and `vulkann.compile`.
- **Release Gate (`tests/test_v091_model_hub.py`):** All 8 reference architectures pass forward, backward, `.safetensors` load/save, `@vulkann.compile`, and `[vk:0, vk:1]` `MultiGPU` smoke tests.

### `0.9.2` — `vulkann.profiler`: Multi-GPU Perfetto Timelines, Roofline & BD-Rate Telemetry
- **Features:** Low-overhead `VkQueryPool` GPU timestamp & pipeline-statistics profiler exporting unified **Perfetto (`trace.json`)** timelines, per-kernel **TFLOPS & GB/s Roofline** utilization, `memory_summary()` arena inspector, and GPU **PSNR / MS-SSIM / BD-Rate** codec evaluation suite.
- **Multi-GPU Invariant:** Clock-calibrates (`VK_EXT_calibrated_timestamps` / host anchor) across heterogeneous GPUs so `vk:0` compute/DMA tracks, `vk:1` compute/DMA tracks, and C++ autograd threads align on **one shared microsecond timeline** in Perfetto!
- **Release Gate (`tests/test_v092_profiler_telemetry.py`):** Profiling overhead `< 2%`; multi-GPU `[vk:0, vk:1]` trace exports valid Perfetto JSON with calibrated cross-GPU tracks and accurate BD-Rate computation.

### `0.9.3` — GPU-Assisted Validation (GPU-AV), Sanitizers, Fuzzing & `1.0-rc1` Freeze
- **Features:** Full suite pass under Khronos `VK_LAYER_KHRONOS_validation` with **GPU-Assisted Validation (GPU-AV)** (catching any out-of-bounds shader pointer/buffer access), `ASan` + `UBSan` + `TSan` C++ CI jobs, `libFuzzer`/Hypothesis fuzzing on `.safetensors`/`.vknn`/GGUF/MNW decoders, public `vulkann-bench` dashboard, and complete documentation site.
- **Multi-GPU Invariant:** `TSan` + GPU-AV concurrent `[vk:0, vk:1]` stress gate (5,000 randomized multi-GPU graph/training/codec steps with zero data races, zero VUIDs, and zero memory leaks).
- **Release Gate (`tests/test_v093_rc_hardening.py`):** 100% pass across all sanitizers, fuzzers, GPU-AV validation layers, and multi-vendor hardware CI runners.

---

## `v1.0.0` — Stable Production Release

- **Final Release Gate:**
  - All `0.2.1` through `0.9.3` gates green across **Linux (`x64`/`ARM64`), Windows (`x64`/`ARM64`), and macOS (`MoltenVK`)** on Intel, AMD, NVIDIA, and Apple GPUs.
  - Locked Semantic Versioning stability guarantee for Python (`vulkann`, `vulkann.nn`, `vulkann.signal`, `vulkann.codec`, `@vulkann.compile`, `@vulkann.slang_kernel`), C/C++ ABI (`libvulkann`), `.vknn` model archives, and deterministic cross-vendor `W8A8` + MNW/`rANS` bitstreams.
