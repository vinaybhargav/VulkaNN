# VulkaNN Roadmap: The Road to `1.0`

> **Vision:** Make **VulkaNN** the premier vendor-agnostic open-source deep learning framework for **custom AI training, real-time inference, and neural audio/video/signal compression**—delivering PyTorch-grade ergonomics, Triton-like custom GPU kernel authoring in Khronos Slang, native Vulkan Video/media zero-copy interop, and zero-Python C++ deployment on **any** Vulkan-capable GPU (NVIDIA, AMD, Intel, Apple Silicon, Qualcomm, ARM).

---

## Where We Stand (`v0.1.0` Baseline — Shipped on PyPI)

`vulkann 0.1.0` establishes the foundational full-stack architecture:
- **Pure Vulkan 1.2+ C++20 Runtime:** 2-level VRAM arena sub-allocator, persistent mapped staging ring, 2-tier disk `VkPipelineCache`, push descriptors (`VK_KHR_push_descriptor`), hardware float atomics (`VK_EXT_shader_atomic_float`), subgroup shuffles, and cooperative matrices (`VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`).
- **92 Slang Compute Kernels:** Tiled & CoopMat GEMM (`fp32`/`fp16`/`int8`/`int4`), FlashAttention-2 (forward + backward), Mamba (S6 selective scan), full Snake periodic activation family (`Snake`, `SnakeBeta`, `SnakeGamma`, `SnakeCos`, `SnakeRational`, `SnakeSinc`), RoPE, SwiGLU, `im2col` Conv2d, LayerNorm/RMSNorm/BatchNorm/GroupNorm, fused AdamW/SGD, Philox GPU PRNG, sorting/scans, and Slang `[Differentiable]` ops.
- **PyTorch-Compatible Python API:** Reverse-mode autograd, custom `autograd.Function`, activation checkpointing, `@vulkann.compile` (`VulkanGraph` command-buffer replay), `amp.autocast` + `GradScaler`, closed-loop heterogeneous `DataParallel` (`MultiGPU`), and zero-dependency `.safetensors` I/O.

---

## Release Milestones at a Glance

```mermaid
flowchart LR
    V01["v0.1 (Shipped): Core Vulkan + Slang"]
    V02["v0.2: Negative-Abstraction C++20, Zero-Dep & vulkann.debug"]
    V03["v0.3: @slang_kernel DSL + Inspector"]
    V04["v0.4: Spectral, Wavelets, DSP & GPU Linalg"]
    V05["v0.5: Video/Audio Codecs + MNW/rANS + Codec Debug"]
    V06["v0.6: QLoRA, QAT & Generative Inference"]
    V07["v0.7: Pipeline Parallelism, ZeRO & Offload"]
    V08["v0.8: Cross-Platform Wheels & libvulkann SDK"]
    V09["v0.9: Hub, Perfetto Profiler & GPU-AV CI"]
    V10["v1.0: Stable Production Release"]

    V01 --> V02 --> V03 --> V04 --> V05 --> V06 --> V07 --> V08 --> V09 --> V10
```

| Milestone | Theme | Primary Goal |
| :--- | :--- | :--- |
| **`v0.2`** | **C++20 Negative-Abstraction, Zero-Dep Core, Compiler & `vulkann.debug`** | Cut ~28% C++ LOC, drop `numpy` dep, `nanobind` C++20 autograd + JIT fusion, zero-stall GPU `NaN` sentinel & crash breadcrumbs |
| **`v0.3`** | **`@vulkann.slang_kernel` DSL** | "Triton for Vulkan" — write & inspect custom `[Differentiable]` GPU kernels in Python |
| **`v0.4`** | **Spectral, Wavelets & DSP Engine** | Pure GPU `fft`/`stft`, `DCT`/`MDCT`, `DWT` wavelets, anti-aliased resampling, GPU `linalg` |
| **`v0.5`** | **Neural Video & Audio Codec Suite** | Flow warp, `DeformConv2d`, `Conv3d`, `GDN`, `RVQ`/`FSQ`, **MNW Arithmetic** & `rANS`, causality & entropy debuggers, Vulkan Video |
| **`v0.6`** | **QLoRA, QAT & Generative Inference** | `vulkann.peft`, QAT, Paged KV-Cache, FlashDecoding, `dp4a` integer GEMM, GGUF/AWQ |
| **`v0.7`** | **Memory-Sharded & Distributed Training** | `PipelineParallel` (for high-res video/LLMs), ZeRO-1/2 sharding, unified-memory offload |
| **`v0.8`** | **Cross-Platform & C++ `libvulkann` SDK** | Windows, macOS (`MoltenVK`), Linux ARM64 wheels + zero-Python C/C++ codec/app runtime |
| **`v0.9`** | **Hub, Profiler & Hardware Matrix CI** | Pretrained Hub loaders, Perfetto Roofline + BD-Rate + VRAM profiler, GPU-AV validation |
| **`v1.0`** | **Production Release** | Stable Python API & C/C++ ABI guarantees, full documentation site, LTS support |

---

## Detailed Milestone Breakdown

### `v0.2` (`0.2.x`) — C++20 Negative-Abstraction Refactor, Zero-Dependency Core, C++20 Autograd & Graph Compiler
**Why it matters:** Simplifies `src/` by **~28% ($\approx -3,800$ lines)** while eliminating global cross-GPU mutex contention, per-dispatch heap allocations, and NumPy host dependencies—creating a faster, cleaner foundation for C++20 autograd and JIT Slang fusion.

- **C++20 "Negative-Abstraction" Engine Overhaul (`src/runtime/` & `src/tensor/`):**
  - **Inline `SmallVec<int64_t, 6>` & `IntrusivePtr<NativeTensor>`:** Zero heap `malloc`s on $\le 6$D tensor views (`transpose`, `permute`, `reshape`, `slice`, broadcasts) and stack-allocated `std::span` buffer dispatch lists.
  - **Shared C++/Slang `shaders/kernel_params.h` + Lock-Free Per-Device `KernelId` Table:** Single source of truth for push-constant POD structs across C++ and Slang; replaces global `cache_mutex` + `std::string` hash lookups with an $O(1)$ per-device `std::array` indexed by `KernelId` (plus deferred dirty-flag `VkPipelineCache` disk flush).
  - **`prepare_f32_dense(...)` Prologue & Safe Per-Device `dummy_buffer`:** Eliminates 70+ duplicated cast/contiguous recursion blocks, fuses strided-dtype casts into one pass, and binds a dedicated read-only zero `dummy_buffer` for optional tensors (preventing read/write `out` buffer aliasing under GPU-AV).
  - **Per-Device `TLSF` Bitmap Arena + Vulkan 1.2 `bufferDeviceAddress` (`BDA`):** Replaces `std::map`/`std::set` Red-Black trees and the global `pool_mutex` with strictly $O(1)$ per-device `TLSF` bitscan sub-allocation (**zero cross-GPU lock contention** during `MultiGPU` training), and passes 64-bit GPU pointers directly in Push Constants where `BDA` is supported (with push-descriptor fallback).
- **Zero-Dependency Core (`dependencies = []` — Buffer Protocol, DLPack & `TensorIterator` SIMD CPU):**
  - **CPython Buffer Protocol (`Py_buffer` / `memoryview`, PEP 688) & DLPack (`__dlpack__` / `from_dlpack`):** Direct C++20 ingestion of scalars, lists, `bytes`/`bytearray`, `array.array`, and `mmap`ped media files with `< 0.2 us` zero-copy buffer views—keeping 100% zero-copy interop when `numpy`, `PyAV`, `Pillow`, or `PyArrow` is installed.
  - **Unified `TensorIterator` + Hoisted `AVX2` / `AVX-512` / `NEON` + OpenMP CPU Loops:** Hoists `switch (op)` out of inner loops, coalesces contiguous dimensions, and vectorizes `device="cpu"` execution (**8–25$\times$ faster than NumPy** while deleting ~1,250 lines of scalar odometer loops).
- **C++20 Reverse-Mode Autograd Engine (`src/autograd/` + `nanobind`):**
  - Move `Node`, `Edge`, topological sort, intrusive reference counting, and multi-device gradient accumulation into C++20 with the GIL released.
  - Migrate bindings from `pybind11` to **`nanobind`** (sharing unified intrusive refcounts) for 3–4$\times$ lower Python call latency and ~3$\times$ smaller `.so` wheels.
- **2-Stage `@vulkann.compile` Graph IR & JIT Fusion:**
  - **Symbolic Shapes (`SymInt`):** Support variable audio clip lengths, variable video resolutions (`720p` / `1080p` / `4K`), and dynamic multi-GPU shard splits without graph-recapture thrashing.
  - **Automatic Pointwise & Reduction Fusion + Liveness Aliasing:** Fuse chains of elementwise math, casts, normalizations, and losses into JIT-compiled `libslang` shaders while aliasing non-overlapping intermediate activation buffers (25–40% lower peak VRAM), backed by **`vulkann.compile.explain(fn)`** to inspect graph breaks, fused Slang code, and buffer reuse.
- **Zero-Stall GPU & Training Diagnostics (`vulkann.debug`):**
  - **Specialization-Constant GPU `NaN`/`Inf` Sentinel (`detect_anomaly`):** Zero-instruction overhead when off; when enabled, Slang kernels atomically log `(op_id, kernel_id, thread_idx, bad_bits)` into a 64-byte per-device host-coherent sentinel buffer (**zero mid-step GPU stalls**), paired with C++ forward Python stack-trace provenance to pinpoint the exact layer and line that birthed a `NaN` or `Inf`.
  - **Vulkan Crash Breadcrumbs & Sync-Stall Detector:** Per-dispatch host-coherent command-buffer markers + `VK_EXT_device_fault` report the exact hung/faulting Slang kernel and tensor shapes on `VK_ERROR_DEVICE_LOST`; `warn_on_sync()` flags accidental blocking GPU$\rightarrow$CPU syncs inside hot loops; `vulkann.vulkan.memory_summary()` attributes `TLSF` VRAM blocks to Python call sites and `nn.Module` names.
  - **Training Health Doctor & Cross-Vendor Parity Inspector:** `GradMonitor` (flagging detached/unused `requires_grad` parameters, layerwise $\|\Delta W\| / \|W\|$ update ratios, `fp16` underflow, and `Snake`/`GDN` saturation), `overfit_single_batch()` sanity runner, `compare_devices(model, x, ["vk:0", "vk:1"])` layer-by-layer ULP/cosine divergence table, and `MultiGPU` replica weight-drift hashing.
- **Exit Gate:** `src/` shrinks by $\ge 25\%$ LOC; `dependencies = []` in `pyproject.toml`; `< 1.0 us` C++ autograd node latency; zero-stall `detect_anomaly` & `compare_devices` verified; zero cross-GPU lock contention and 100% heterogeneous `[vk:0, vk:1]` `MultiGPU` parity across every `0.2.x` sub-release.

---

### `v0.3` — Custom AI Kernel Authoring (`@vulkann.slang_kernel` — "Triton for Vulkan")
**Why it matters:** Custom codec and AI builders constantly invent new quantizers, motion-warping stencils, scan recurrences, and perceptual metrics—and shouldn't have to rebuild C++ to run them at peak GPU speed across vendors.

- **Inline Slang JIT Decorator (`@vulkann.slang_kernel`):**
  - Author Slang compute shaders or `[Differentiable]` device functions directly in Python strings or `.slang` files.
  - Automatic `libslang` reflection to infer buffer bindings, tensor strides, push-constant structs, workgroup sizes, and shared memory, plus **`kernel.inspect(device)`** (`VK_KHR_pipeline_executable_properties` reporting VGPR/SGPR register pressure, register spills, subgroup width, and `groupshared` usage per GPU).
- **Automatic Forward + Backward Kernel Generation:**
  - Functions marked `[Differentiable]` automatically emit **both** the forward SPIR-V kernel and Slang's `bwd_diff` backward SPIR-V kernel, registering directly as a differentiable `vulkann` operator.
- **Hardware Autotuner (`@vulkann.autotune`):**
  - Sweep tile dimensions and subgroup sizes via `VkQueryPool` hardware timestamps and cache optimal configurations per GPU device.
- **Exit Gate:** Implement a custom differentiable warping kernel or custom perceptual filter in $\le 30$ lines of Python+Slang with zero C++ rebuilds, passing `gradcheck` on `vk:0` and `vk:1`.

---

### `v0.4` — Spectral, Wavelet, Signal Analysis & Numerical Completeness (`vulkann.signal` & `vulkann.fft`)
**Why it matters:** Replaces remaining CPU `.numpy()` fallbacks (`fft`, `linalg`) with 100% GPU Slang kernels and equips VulkaNN with a complete digital signal processing (DSP) and time-frequency toolkit for audio, RF/sensor signals, and frequency-aware video compression.

- **Pure Slang `vulkann.fft` & Time-Frequency Transforms (`shaders/fft.slang`):**
  - Native `complex64` (`cfloat`) and `complex32` (`chalf`) tensor dtypes (`real`, `imag`, `abs`, `angle`, `polar`, `conj`, `view_as_real`, `view_as_complex`).
  - Shared-memory Stockham / Cooley-Tukey radix-2/4/8 + Bluestein arbitrary-length GPU kernels for 1D/2D/3D `fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `rfft2`, `irfft2`, `stft`, and overlap-add COLA `istft` (with Hann, Hamming, Blackman, Kaiser, and Vorbis/Sine windows) with full autograd.
- **Cosine & Wavelet Transforms for Media Compression (`shaders/dct_wavelet.slang`):**
  - **Differentiable `DCT-II` / `DCT-III (IDCT)` & `DST`:** Fast 1D and tiled 2D (`8x8`, `16x16`, `32x32`) block transforms for frequency-domain video conditioning and hybrid transform-neural codecs.
  - **Differentiable `MDCT` / `IMDCT`:** Windowed Modified Discrete Cosine Transform with time-domain aliasing cancellation (TDAC) for hybrid neural audio codecs.
  - **1D / 2D / 3D Discrete Wavelet Transforms (`DWT` / `IDWT`):** Haar, Daubechies (`db2`–`db8`), and **CDF 9/7 & LeGall 5/3 lifting-scheme wavelets** for multi-resolution spatial/temporal subband decomposition without VRAM bloat.
- **Differentiable DSP & Anti-Aliased Resampling (`vulkann.signal`):**
  - **Polyphase Kaiser-Sinc Anti-Aliased Resampling:** Alias-free 1D audio upsampling/downsampling (critical alongside `Snake`/`SnakeBeta` periodic activations) and 2D anti-aliased Lanczos/bicubic pyramid resizing for multi-scale video codecs.
  - Differentiable FIR/IIR filtering (`fftconvolve`, biquad cascades), **Hilbert transform** (analytic signal, instantaneous envelope & phase), **Constant-Q Transform (CQT)**, and Mel / Bark / ERB filterbanks.
- **Pure Slang `vulkann.linalg` & Extended Dtypes:**
  - Batched GPU `cholesky`, `triangular_solve`, `lu_factor`/`solve`, `inv`, `qr`, `svd`, and `eigh` (zero CPU NumPy transfers—enabling GPU LPC/autocorrelation/Wiener filtering and whitening transforms).
  - Native GPU `bfloat16` (`VK_KHR_shader_bfloat16` + `uint16` fallback), signed `int8`, and `float8_e4m3fn` / `float8_e5m2`.
- **Exit Gate:** Zero `.numpy()` host fallbacks anywhere in `vulkann/`; all `fft`, `stft`, `dct`, `mdct`, `dwt`, and `linalg` ops pass `gradcheck` across `cpu`, `vk:0`, and `vk:1`.

---

### `v0.5` — Neural Video, Audio & Signal Codec Suite (`vulkann.codec`)
**Why it matters:** Purpose-built building blocks to train and deploy state-of-the-art **lossy neural video codecs** (DCVC-family, Scale-Space Flow, Cool-Chic / NeRV, VQ/Cosmos video tokenizers) and **lossy neural audio codecs** (DAC / EnCodec / BigVGAN) at real-time frame rates.

- **Motion Compensation, Warping & Spatiotemporal Layers:**
  - **Sub-Pixel Warping (`shaders/warp.slang`):** Fused 2D/3D `F.grid_sample` (bilinear, bicubic, border/reflection/zeros padding) with race-free analytical backward (`d_input` & `d_flow`), plus trilinear **Scale-Space Flow** warping (`F.scale_space_warp`) to model motion blur and disocclusions cleanly.
  - **Modulated Deformable Convolution v2 (`ops.deform_conv2d`):** Multi-offset learned feature-domain motion alignment (the core alignment primitive in modern DCVC conditional video codecs).
  - **Spatiotemporal Convolutions & Sub-Pixel Upsampling:** `Conv3d`, `ConvTranspose3d`, **Causal `Conv3d`** (strictly zero future-frame leakage for low-latency streaming video & audio), `(2+1)D` factorized blocks, `PixelShuffle` / `PixelUnshuffle` (`DepthToSpace` / `SpaceToDepth`), and 3D `VoxelShuffle`.
  - **Generalized Divisive Normalization (`nn.GDN` & `nn.IGDN`):** Fused Slang local divisive normalization layers proven to decorrelate natural image/video statistics far more compactly than `LayerNorm` or `BatchNorm`.
  - **Windowed Spatiotemporal Attention & 2D/3D Mamba:** 2D/3D Shifted-Window Attention (Swin) and multi-directional 2D/3D Selective State-Space scans (`ssm_scan_2d`, `ssm_scan_3d`) for linear-time full-frame context.
  - **Reference Optical Flow Backbones (`vulkann.codec.flow`):** Lightweight, trainable multi-scale Pyramid Flow (SpyNet / PWC-Lite / RAFT-Lite) modules ready to drop into P-frame and B-frame video codecs.
- **Learned Entropy Models & Discrete Latent Bottlenecks (`vulkann.codec.entropy`):**
  - **Variational Rate-Distortion Priors:** `nn.EntropyBottleneck` (non-parametric factorized density with additive uniform noise $\mathcal{U}(-\frac{1}{2}, \frac{1}{2})$ & STE rounding), `nn.GaussianConditional`, and `nn.LaplaceConditional` with **Dual-Checkerboard & Channel-Autoregressive Context** helpers for parallel 2-step spatial-temporal decoding.
  - **Variable-Bitrate Conditioning:** Gain-Unit / $\lambda$-modulated AdaLN layers so a **single** trained video or audio model smoothly spans an entire continuous bitrate/quality curve ($R + \lambda D$).
  - **Vector & Lookup-Free Quantizers:** `nn.VQEmbedding`, **`nn.ResidualVQ` (RVQ)** (multi-codebook residual quantization with quantizer dropout, EMA updates, and dead-code revival), **`nn.FiniteScalarQuantization` (FSQ)**, and **`nn.LookupFreeQuantization` (LFQ)** (zero codebook collapse for large video/audio tokenizers).
  - **Moffat–Neal–Witten (MNW) Arithmetic & Carryless Range Coders (`shaders/arithmetic_mnw.slang` & C++ SIMD):**
    - **Primary Low-Overhead Stream Coder:** FIFO forward-streaming 32/64-bit integer **Moffat–Neal–Witten (MNW)** arithmetic coder and carryless range coder with near-zero termination overhead (2–4 bytes per slice, avoiding `rANS`'s heavy per-lane state-flush tax and reverse-LIFO buffering on small tiles, motion vectors, and low-latency audio packets).
    - **Tile/Row-Sliced GPU & AVX2/NEON Parallel MNW:** Independent wavefront/tile-sliced MNW streams across spatial macroblocks/channels so 1080p/4K video latents and dynamic context-adaptive CDFs encode/decode in parallel at **100+ fps**.
    - **Differentiable MNW Surrogate Loss (`nn.MNWArithmeticLoss`):** Straight-Through Estimator (STE) over finite-precision MNW integer cumulative frequency buckets ($c_s \ge 1, \sum c_s = 2^B$) and interval-truncation overhead so neural priors optimize directly for **true coded bits** rather than idealized float cross-entropy.
  - **GPU Parallel Interleaved `rANS` Coder (`shaders/rans.slang`):** Optional multi-stream Asymmetric Numeral Systems backend kept alongside MNW for large bulk static-distribution tensor payloads where LIFO buffering and lane-flush headers amortize cleanly.
- **Perceptual Audio, Video & Adversarial Loss Suite (`vulkann.codec.losses`):**
  - **Video & Image Perceptual Losses:** Fused Slang **`SSIM` & `MS-SSIM`** (forward + analytical backward), differentiable color-space conversions (**RGB $\leftrightarrow$ YCbCr BT.601/BT.709/BT.2020, YUV 4:2:0 / 4:2:2 chroma subsampling, and perceptual Oklab**), 2D FFT/DWT focal frequency loss, lightweight native **LPIPS / DISTS** perceptual loss, and **Multi-Scale 2D & 3D Spatiotemporal PatchGAN** discriminators (with Hinge/Relativistic loss & R1 gradient penalty).
  - **Audio & Signal Perceptual Losses:** **`MultiResolutionSTFTLoss`**, Multi-Scale Mel-Spectrogram Loss, Phase / Instantaneous-Frequency / Group-Delay consistency loss, Multi-Period (MPD) & Multi-Band STFT Discriminators (MRD), and **SI-SDR**.
- **Neural Codec & Streaming Debuggers (`vulkann.debug.codec`):**
  - **Strict Causality / Future-Leakage Tester (`check_causality`):** Perturbs future frames/samples $t > t_0$ on GPU and asserts all outputs at $t \le t_0$ change by **strictly `0.0`**—instantly catching subtle padding, stride, normalization, or temporal-mask leaks in streaming audio and P-frame video codecs.
  - **Entropy Prior Sync & Bitstream Auditor (`EntropyAuditor`):** Verifies bit-for-bit CDF parity between encoder and decoder before MNW/`rANS` coding (preventing catastrophic bitstream desync), generates per-frame spatial **bits-per-pixel (`bpp`) heatmaps**, and tracks **`RVQ`/`VQ` codebook perplexity & dead-code %**.
- **Zero-Copy Vulkan Video & Display Interop (VulkaNN's Native Advantage):**
  - Direct zero-copy import/export between `VkImage` (`NV12`, `YUV420p`, `P010` 10-bit HDR), **`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`**, and `vulkann.Tensor`—allowing hybrid codecs or neural post-processors/super-resolution to read hardware-decoded frames and render straight to a `VkSwapchainKHR` display with **zero PCIe copies**.
- **Exit Gate:** Train an end-to-end variable-rate neural P-frame video codec (`I-frame + Motion Flow + Deformable Contextual Latent + Hyperprior + MNW Arithmetic / rANS Coder`) entirely in VulkaNN, decoding 720p/1080p frames in real time ($\ge 30\text{ fps}$) on discrete Vulkan GPUs.

---

### `v0.6` — Parameter-Efficient Fine-Tuning (`peft`), QAT & Generative Inference
**Why it matters:** Enables rapid customization of large sequence/multimodal backbones and ultra-fast low-bit integer deployment across edge and desktop GPUs.

- **PEFT & Quantization-Aware Training (`vulkann.peft`, `vulkann.quantization.qat`):**
  - Native **LoRA, QLoRA (NF4 / Int4 base + FP16/BF16 adapters), and DoRA** modules for both `Linear` and `Conv2d`/`Conv3d` layers (enabling fast per-content or per-domain codec adaptation too!).
  - First-class QAT module (`FakeQuantize`, per-channel/per-group scales, learned step-size **LSQ** quantizers) ensuring deterministic integer inference parity across GPU vendors (critical so encoder and decoder entropy tables never drift across Intel vs. NVIDIA vs. AMD GPUs!).
- **High-Throughput Sequence & Token Inference (`vulkann.inference`):**
  - **Paged KV-Cache & Split-K FlashDecoding (`shaders/flash_decoding.slang`):** High-occupancy decoding for autoregressive transformers and discrete audio/video token generators.
  - **Hardware Integer Dot Products (`VK_KHR_shader_integer_dot_product`):** Deterministic `W8A8` and `W4A8` `dp4a` / integer MAD kernels—guaranteeing **bit-identical cross-vendor entropy prior evaluation** (eliminating floating-point drift in autoregressive entropy models!).
  - **Fused GPU Sampling & Weight Formats:** On-GPU `top_k` / `top_p` / `min_p` sampling + direct GGUF, AWQ, and GPTQ checkpoint loaders.
- **Exit Gate:** Cross-vendor deterministic `W8A8` integer forward pass produces **100% bit-identical** integer logits across CPU, Intel `vk:0`, and NVIDIA/AMD `vk:1` (preventing catastrophic arithmetic/rANS desync in neural codecs).

---

### `v0.7` — Memory-Sharded, Pipeline & Heterogeneous Distributed Training
**Why it matters:** Training multi-frame Temporal Video Codecs (unrolling 5–16 HD frames through optical flow + 3D context + GAN discriminators) is notoriously VRAM-hungry.

- **Heterogeneous Pipeline Parallelism (`nn.PipelineParallel`):**
  - Partition encoder, motion network, hyperprior, decoder, and GAN discriminators across asymmetric GPUs with 1F1B micro-batch scheduling.
- **ZeRO-1 / ZeRO-2 Optimizer & Gradient Sharding (`vulkann.distributed.fsdp`):**
  - Shard `AdamW` states and gradients across all local Vulkan GPUs using overlapped DMA transfer queues (`VK_KHR_timeline_semaphore`).
- **Unified Memory & Host-Pinned Offload (`Zero-Offload`):**
  - Stream optimizer states and multi-frame activation checkpoints into pinned host RAM or zero-copy `DEVICE_LOCAL | HOST_VISIBLE` unified memory (Apple Silicon, AMD Ryzen AI APUs, Intel Arc/Iris Xe).
- **Vendor-Agnostic Multi-Node Collectives (`vulkann.distributed`):**
  - Zero-NCCL `all_reduce`, `all_gather`, and `reduce_scatter` over TCP/IP, shared memory, and RDMA.
- **Exit Gate:** Train a 7-frame unrolled HD neural video codec + 3D PatchGAN discriminator across asymmetric GPUs + host-offload without OOM at $\ge 75\%$ scaling efficiency.

---

### `v0.8` — Universal Cross-Platform Wheels & Standalone C++ SDK (`libvulkann`)
**Why it matters:** A video or audio codec trained in Python needs to ship as a fast, lightweight native library inside media players, FFmpeg/GStreamer pipelines, mobile apps, browsers, and game engines—without bundling Python.

- **Prebuilt PyPI Binary Wheels Everywhere:**
  - **Linux:** `manylinux_2_34_x86_64` and `manylinux_2_34_aarch64` (ARM64 servers, Jetson, Raspberry Pi 5).
  - **Windows:** `win_amd64` and `win_arm64` (NVIDIA, AMD, Intel Arc, Snapdragon X Adreno).
  - **macOS:** `macosx_11_0_arm64` bundling **MoltenVK** (`Vulkan -> Metal`) for Apple Silicon M1–M4.
- **Standalone Zero-Python C/C++20 Runtime (`libvulkann` + `.vknn` Format):**
  - Export `@vulkann.compile`d encoder/decoder graphs + quantized weights into a self-contained `.vknn` file.
  - Embeddable C API (`vulkann_c.h`) and C++20 SDK (`< 5 MB` binary footprint) ready to plug directly into **FFmpeg / libavcodec**, **GStreamer**, **Android NDK / iOS**, Rust crates, or Vulkan game engines.
- **Exit Gate:** Export a trained VulkaNN audio or video decoder to `.vknn` and decode a media stream from a standalone C++ CLI / player with zero Python dependencies.

---

### `v0.9` — Pretrained Hub, Perfetto Roofline Profiler & Multi-Vendor CI
**Why it matters:** Gives researchers instant visibility into kernel bottlenecks, rate-distortion curves, and rock-solid multi-vendor driver reliability before `1.0`.

- **Pretrained Architecture & Codec Hub (`vulkann.hub`):**
  - Clean, single-file reference architectures + `.safetensors` loaders for vision/video/audio/LLM backbones (**ConvNeXt**, **Swin**, **RAFT-Lite**, **DAC-style Audio Autoencoder**, **DCVC-Lite Video Codec**, **Whisper**, **LLaMA / Qwen**, **DiT**).
- **Hardware Vulkan & Rate-Distortion Profiler (`vulkann.profiler`):**
  - `VkQueryPool` hardware timestamp profiler exporting **Perfetto (`trace.json`)** timelines, per-kernel **TFLOPS / GB/s Roofline** metrics, and VRAM arena fragmentation snapshots.
  - Built-in media evaluation utilities: GPU **PSNR (RGB / YUV-6:1:1)**, **MS-SSIM**, **BD-Rate (Bjøntegaard Delta Rate)** curve calculator, and **FPS / bits-per-pixel (`bpp`)** telemetry.
- **Multi-Vendor Hardware CI & GPU-Assisted Validation:**
  - Continuous testing across **Mesa Lavapipe**, **Intel Arc/Xe**, **AMD RDNA**, **NVIDIA RTX**, and **Apple Silicon (MoltenVK)** under `VK_LAYER_KHRONOS_validation` (GPU-AV) + `ASan`/`UBSan`/`TSan`.

---

### `v1.0.0` — Stable Production Release
- **API, Bitstream & ABI Stability Guarantee:** Semantic Versioning commitment across `vulkann.*`, `vulkann.signal`, `vulkann.codec`, `@vulkann.compile`, `@vulkann.slang_kernel`, `.vknn` model bundles, and the `libvulkann` C/C++ ABI.
- **Cross-Vendor Determinism Guarantee:** Deterministic integer (`W8A8`) prior paths + **MNW Arithmetic & `rANS`** bitstream specifications ensuring bitstreams encoded on an NVIDIA desktop decode bit-identically on an Intel laptop, AMD handheld, Apple Silicon Mac, or mobile phone.

---

## Non-Goals (Keeping VulkaNN Focused & Lean)
1. **No CUDA, ROCm, cuDNN, or NCCL:** 100% open Khronos Vulkan + Slang everywhere.
2. **No Multi-Gigabyte Wheel Bloat or Mandatory Dependencies:** Core `vulkann` wheels stay compact (`< 5 MB` runtime) with **zero required third-party Python dependencies** (`dependencies = []`), interoperating zero-copy via the CPython Buffer Protocol and DLPack.
3. **No Black-Box Monoliths:** Every layer, quantizer, flow warper, and entropy model stays modular and hackable so codec and AI researchers can swap any component cleanly.
