"""
Universal Pre-Training for Hybrid BWT + MTF + RLE 1.25M Q8 E8-Gosset Transformer.

Training Constraints & Features:
  - 100% Khronos Vulkan Compute on device 'vk:0' (Intel Iris Xe).
  - Zero CUDA / ROCm.
  - Zero .numpy() in the forward/backward compute graph.
  - E8 Gosset Lattice Quantization-Aware Training (STE).
  - Context window: 512 tokens.
  - Live ASCII progress bar with percentage, tokens/sec, and cross-entropy loss.
  - Saves weights to universal_hybrid_q8.safetensors.
"""

import os
import sys
import time
import glob
import gzip
import numpy as np
import vultorch as torch
import vultorch.nn as nn
from vultorch.optim import AdamW

from examples.universal_compressor.model_qat import UniversalQATTransformer
from examples.universal_compressor.transforms import forward_transforms


def collect_diverse_training_data(max_bytes: int = 300_000) -> bytes:
    """Collects multi-domain text from documentation, source code, and benchmark data."""
    buffer = bytearray()
    candidates = []

    # Check benchmark data
    bdata = os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "data")
    if os.path.exists(bdata):
        for f in os.listdir(bdata):
            if f.endswith(".txt"):
                candidates.append(os.path.join(bdata, f))

    # Check system docs
    for doc in glob.glob("/usr/share/doc/**/*", recursive=True):
        if os.path.isfile(doc) and not os.path.islink(doc):
            candidates.append(doc)
            if len(candidates) > 50:
                break

    for path in candidates:
        try:
            if path.endswith(".gz"):
                with gzip.open(path, "rb") as f:
                    chunk = f.read(50_000)
            else:
                with open(path, "rb") as f:
                    chunk = f.read(50_000)
            if b"\x00" not in chunk[:512] and len(chunk) > 256:
                buffer.extend(chunk)
                if len(buffer) >= max_bytes:
                    break
        except Exception:
            continue

    return bytes(buffer[:max_bytes])


def train_hybrid_universal():
    device = "vk:0"
    print(f"🚀 Initializing Hybrid BWT+MTF+RLE Q8 E8-Gosset Pre-Training on {device}...")

    # 1. Collect training text
    raw_data = collect_diverse_training_data(max_bytes=250_000)
    print(f"📦 Collected {len(raw_data):,} bytes of diverse raw text.")

    # 2. Transform via BWT -> MTF -> RLE
    print("🔄 Passing raw text through BWT -> MTF -> RLE transform pipeline...")
    transformed_data, _ = forward_transforms(raw_data, block_size=32768)
    print(
        f"⚡ Transformed to {len(transformed_data):,} tokens "
        f"({len(transformed_data) / len(raw_data) * 100:.1f}% of raw size)."
    )

    # 3. Model setup (Context length = 512)
    context_len = 512
    batch_size = 8
    lr = 1e-3
    epochs = 3

    model = UniversalQATTransformer(context_len=context_len, device=device)
    print(f"🧠 Universal Q8 E8-Gosset Transformer: {model.num_parameters:,} parameters (~1.25M)")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    # Prepare dataset slices
    num_tokens = len(transformed_data)
    stride = 256
    samples = []
    for i in range(0, num_tokens - context_len - 1, stride):
        x_seq = list(transformed_data[i : i + context_len])
        y_seq = list(transformed_data[i + 1 : i + context_len + 1])
        samples.append((x_seq, y_seq))

    num_samples = len(samples)
    print(f"📊 Training Dataset: {num_samples:,} sequences of context length {context_len}.")

    total_steps = (num_samples // batch_size) * epochs
    step_count = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        indices = np.random.permutation(num_samples)
        for b in range(0, num_samples - batch_size + 1, batch_size):
            step_count += 1
            b_indices = indices[b : b + batch_size]
            bx = np.array([samples[idx][0] for idx in b_indices], dtype=np.int64)
            by = np.array([samples[idx][1] for idx in b_indices], dtype=np.int64)

            tx = torch.tensor(bx, device=device)
            ty = torch.tensor(by, device=device)

            optimizer.zero_grad()
            logits = model(tx)  # [B, K, 256]

            # Cross entropy loss
            B, K, V = logits.shape
            logits_flat = logits.reshape(B * K, V)
            ty_flat = ty.reshape(B * K)

            loss = loss_fn(logits_flat, ty_flat)
            loss.backward()
            optimizer.step()

            # Live ASCII progress bar reporting
            if step_count % 5 == 0 or step_count == total_steps:
                pct = (step_count / total_steps) * 100.0
                elapsed = time.time() - t_start
                tok_sec = (step_count * batch_size * context_len) / max(1e-4, elapsed)
                rem_sec = (total_steps - step_count) / max(1e-4, step_count / max(1e-4, elapsed))

                loss_val = float(loss.item())
                b_per_byte = loss_val / 0.693147  # nats to bits/byte

                bar_len = 25
                filled = int(bar_len * (step_count / total_steps))
                bar = "█" * filled + "░" * (bar_len - filled)

                sys.stdout.write(
                    f"\r[{bar}] {pct:5.1f}% | Ep {epoch}/{epochs} | "
                    f"Loss: {loss_val:.3f} nats ({b_per_byte:.2f} b/B) | "
                    f"{tok_sec:,.0f} tok/s | ETA: {rem_sec:4.1f}s"
                )
                sys.stdout.flush()

    sys.stdout.write("\n")
    print(f"✅ Training completed in {time.time() - t_start:.2f}s on {device}!")

    # Freeze INT8 weights
    print("🔒 Freezing weights to discrete INT8 E8-Gosset representation...")
    model.freeze_and_quantize_int8()

    out_weights = os.path.join(os.path.dirname(__file__), "universal_hybrid_q8.safetensors")
    torch.save_safetensors(model.state_dict(), out_weights)
    print(
        f"💾 Saved pre-trained weights to: {out_weights} ({os.path.getsize(out_weights):,} bytes)"
    )


if __name__ == "__main__":
    train_hybrid_universal()
