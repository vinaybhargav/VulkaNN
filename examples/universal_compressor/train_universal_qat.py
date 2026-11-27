#!/usr/bin/env python3
"""
Pre-train Universal 1.25M Parameter Q8 QAT Byte Transformer on Multi-Domain Text.
Trained entirely in 8-bit quantized weight space via Straight-Through Estimators (STE).
"""

import os
import sys
import time
import argparse
import numpy as np

import vultorch as torch
import vultorch.nn as nn
import vultorch.optim as optim

try:
    from .model_qat import UniversalQATTransformer
except ImportError:
    from model_qat import UniversalQATTransformer


def collect_training_corpora() -> bytes:
    """Collects multi-domain text for foundation pre-training."""
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    bench_data_dir = os.path.abspath(os.path.join(cur_dir, "..", "..", "benchmarks", "data"))

    data = bytearray()

    # 1. Sample book (Sun Tzu's Art of War)
    sample_book = os.path.join(cur_dir, "sample_book.txt")
    if os.path.exists(sample_book):
        with open(sample_book, "rb") as f:
            data.extend(f.read())

    # 2. Wikipedia slice (if available)
    enwik = os.path.join(bench_data_dir, "enwik_slice.txt")
    if os.path.exists(enwik):
        with open(enwik, "rb") as f:
            data.extend(f.read()[:100_000])

    # 3. Technical & software license documentation
    corp_tech = os.path.join(bench_data_dir, "corpus_technical.txt")
    if os.path.exists(corp_tech):
        with open(corp_tech, "rb") as f:
            data.extend(f.read()[:100_000])

    if len(data) == 0:
        # Fallback synthetic diverse text
        text = (
            "VulTorch: High-Performance Pure Vulkan Deep Learning Framework. "
            "Universal 8-Bit Quantization-Aware Neural Text Compressor. "
            "Eliminating CUDA lock-in across AMD, Intel, and NVIDIA GPUs. "
        ) * 500
        data.extend(text.encode("utf-8"))

    return bytes(data)


def pretrain_qat_universal(
    output_path: str = "universal_model_q8.safetensors",
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.002,
    context_len: int = 32,
    device: str = "vk:0",
):
    print("=" * 75)
    print("🌍 VulTorch Universal Neural Codec: 1.25M Q8 QAT Pre-Training")
    print("=" * 75)

    data = collect_training_corpora()
    N = len(data)
    print(f"📚 Training Corpus: {N:,} bytes loaded from multi-domain texts")

    # Discover devices
    dev_count = torch.vulkan.device_count()
    devices = [f"vk:{i}" for i in range(dev_count)] if dev_count > 1 else [device]
    master_dev = devices[0]

    # Initialize 1.25M parameter model
    model = UniversalQATTransformer(context_len=context_len, device=master_dev)
    print(f"🔧 Model Architecture: {model.num_parameters:,} parameters (1.25 MB in INT8)")

    if len(devices) > 1:
        print(f"⚡ Heterogeneous Multi-GPU Acceleration enabled across {devices}:")
        for d in devices:
            d_idx = int(d.split(":")[-1])
            print(f"   - {d}: {torch.vulkan.get_device_name(d_idx)}")
        parallel_model = nn.DataParallel(model, device_ids=devices)
    else:
        print(f"⚡ Single GPU Mode on {master_dev} ({torch.vulkan.get_device_name(0)})")
        parallel_model = model

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Build sequence index pool
    padded = bytes([0] * context_len) + data
    num_samples = N
    num_batches = (num_samples + batch_size - 1) // batch_size

    print(
        f"\n🏋️  Starting QAT Training: {epochs} epochs ({num_batches} batches/epoch, batch size {batch_size})...\n"
    )
    t0 = time.time()
    total_steps = epochs * num_batches
    global_step = 0

    for ep in range(1, epochs + 1):
        perm = np.random.permutation(num_samples)
        total_loss = 0.0

        for b in range(num_batches):
            global_step += 1
            idx = perm[b * batch_size : min((b + 1) * batch_size, num_samples)]
            bsz = len(idx)

            # Build [B, K] context windows and [B] targets
            bx_list = [list(padded[i : i + context_len]) for i in idx]
            by_list = [padded[i + context_len] for i in idx]

            bx = torch.tensor(np.array(bx_list, dtype=np.int64), device=master_dev)
            by = torch.tensor(np.array(by_list, dtype=np.int64), device=master_dev)

            optimizer.zero_grad()
            if hasattr(parallel_model, "reduce_gradients"):
                parallel_model.zero_grad()
                logits = parallel_model(bx)  # [B, K, 256]
                last_logits = logits[:, -1, :]
                loss = criterion(last_logits, by)
                loss.backward()
                parallel_model.reduce_gradients()
            else:
                logits = parallel_model(bx)
                last_logits = logits[:, -1, :]
                loss = criterion(last_logits, by)
                loss.backward()

            optimizer.step()
            total_loss += loss.item() * bsz

            # Live ASCII Progress Bar every 50 batches or at end of epoch
            if b % 50 == 0 or b == num_batches - 1:
                pct = (global_step / total_steps) * 100.0
                bar_len = 25
                filled = int(bar_len * (global_step / total_steps))
                bar = "█" * filled + "░" * (bar_len - filled)
                elapsed = time.time() - t0
                speed = (global_step * batch_size) / max(elapsed, 1e-4)
                curr_loss = loss.item()
                bpc = curr_loss / np.log(2)
                eta = (elapsed / global_step) * (total_steps - global_step)
                print(
                    f"\r[{bar}] {pct:5.1f}% | Ep {ep}/{epochs} (B {b:4d}/{num_batches}) | "
                    f"Loss: {curr_loss:.3f} ({bpc:.2f} b/B) | {speed:6.1f} B/s | ETA: {eta:4.0f}s",
                    end="",
                    flush=True,
                )

        avg_loss = total_loss / num_samples
        bpc = avg_loss / np.log(2)
        print(
            f"\n   ↳ Epoch {ep:2d}/{epochs:2d} Complete | Avg Loss: {avg_loss:.4f} nats | Entropy: {bpc:.2f} bits/byte"
        )

    torch.vulkan.synchronize_all()
    print(f"\n✅ Pre-Training Completed in {time.time() - t0:.2f}s!")

    # Freeze to true INT8 discrete representation
    print(f"💎 Freezing and Quantizing Weights to INT8...")
    model.freeze_and_quantize_int8()

    # Save to zero-dependency .safetensors
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(cur_dir, output_path)
    torch.save_safetensors(model.state_dict(), out_file)
    file_size = os.path.getsize(out_file)
    print(
        f"🎉 Saved Universal INT8 Codec: {out_file} ({file_size:,} bytes, {file_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal Q8 QAT Pre-Training")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate")
    args = parser.parse_args()

    pretrain_qat_universal(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
