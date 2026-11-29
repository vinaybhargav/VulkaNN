# Universal Neural Text Compressor Example Project

A complete, self-contained neural text compression project showcasing **VulkaNN**'s capabilities for deep autoregressive probability modeling, multi-GPU training, and lossless arithmetic range coding.

## Key Features Showcased
1. **Deep Autoregressive Architecture:**
   - 1M-parameter embedding + dense autoregressive MLP with residual connections predicting byte probability distributions $P(b_t \mid b_{<t})$.
2. **Heterogeneous Multi-GPU Training:**
   - Seamlessly balances training batches across mixed-vendor GPUs (e.g. Intel Iris Xe + NVIDIA RTX) via `vulkann.nn.DataParallel`.
3. **Lossless Arithmetic Range Coding:**
   - Custom 32-bit integer arithmetic range encoder & decoder driven by GPU neural likelihood estimates, delivering 100% bit-exact lossless roundtrips.

## Universal 1.25M Q8 QAT Neural Codec (Zero Per-File Training)
A standalone pure-Python universal text compressor powered by a **1.25M-parameter Q8 Quantization-Aware Trained (QAT) Causal Byte Transformer**:
- **Zero Per-File Training:** Generalizes across arbitrary multi-domain text without fine-tuning on the input file.
- **Lives and Breathes 8-Bits:** Discrete INT8 quantized weights with Straight-Through Estimators (STE).
- **Architecture:** `d_model=256`, `n_heads=4`, `n_layers=2`, `d_ff=384`, context window of 32 bytes, fused Slang FlashAttention, and SwiGLU feedforward blocks.
- **Pure Python Codec:** `examples/universal_compressor/codec.py` performs batched GPU probability inference combined with a 32-bit integer arithmetic range coder, guaranteeing 100% bit-exact SHA-256 lossless roundtrips.

### Running the Q8 Universal Codec
```bash
# Compress an arbitrary file without any training
python3 -m examples.universal_compressor.codec -c my_document.txt -o my_document.vtc8 --device vk:0

# Decompress back to original text with bit-exact SHA-256 match
python3 -m examples.universal_compressor.codec -d my_document.vtc8 -o my_document_restored.txt --device vk:0

# Verify bit-exact parity
sha256sum my_document.txt my_document_restored.txt
```

### Files
- `model_qat.py`: 1.25M parameter `UniversalQATTransformer`, `FakeQuantizeSTE`, and INT8 quantization routines.
- `train_universal_qat.py`: Multi-GPU (`vk:0` + `vk:1`) DataParallel universal pretraining with live ASCII progress bar and ETA.
- `codec.py`: Pure Python universal compressor & decompressor CLI using 32-bit arithmetic range coding.
- `universal_model_q8.safetensors`: Pre-trained Q8 universal weights (1,250,560 parameters).
- `neural_text_compressor.py`: Legacy single-file neural compression model.
- `compress_cli.py`: Production CLI tool for the single-file compressor.
- `test_lossless_roundtrip.py`: Verification script confirming byte-for-byte exact matches and SHA-256 parity.
- `pretrain_universal_codec.py`: Multi-domain pretraining utility.
- `download_benchmark_data.py`: Downloads standard compression benchmarks (e.g., enwik8 / Calgary corpus).
- `benchmark_vs_cpu.py`: Comprehensive benchmark suite comparing VulkaNN Multi-GPU against CPU compressors (LZMA, gzip).
- `sample_book.txt`: Standard text corpus for training and compression testing.

## Quick Start

### 1. Verify Lossless Roundtrip
```bash
python3 -m examples.universal_compressor.test_lossless_roundtrip
```

### 2. Compress & Decompress Files via CLI
```bash
# Compress
python3 -m examples.universal_compressor.compress_cli -c input.txt -o compressed.vulc --device vk:0

# Decompress
python3 -m examples.universal_compressor.compress_cli -d compressed.vulc -o restored.txt --device vk:0
```
