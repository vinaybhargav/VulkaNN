#!/usr/bin/env python3
"""
Universal Neural Text Codec (Zero Per-File Training).
Compresses and decompresses text files losslessly in pure Python on Vulkan GPUs
using a frozen pre-trained 1.25M parameter Q8 QAT Byte Transformer.
"""

import os
import sys
import time
import struct
import argparse
import numpy as np

import vultorch as torch
from vultorch.utils.range_coder import RangeCoder

try:
    from .model_qat import UniversalQATTransformer
except ImportError:
    from model_qat import UniversalQATTransformer


def load_universal_model(weights_path: str = None, device: str = "vk:0") -> UniversalQATTransformer:
    """Loads the pre-trained 1.25M Q8 QAT model onto the target Vulkan device."""
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    if weights_path is None:
        weights_path = os.path.join(cur_dir, "universal_model_q8.safetensors")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Pre-trained weights not found at {weights_path}. "
            f"Run python3 -m examples.universal_compressor.train_universal_qat first!"
        )

    model = UniversalQATTransformer(device=device)
    state_dict = torch.load_safetensors(weights_path, device=device)
    model.load_state_dict(state_dict)
    model.freeze_and_quantize_int8()
    return model


def compress_text(
    model: UniversalQATTransformer,
    data: bytes,
    batch_size: int = 512,
    device: str = "vk:0",
    show_progress: bool = True,
) -> bytes:
    """
    Compresses unseen data in pure Python on Vulkan GPU using frozen pre-trained weights.
    Zero training on the input data.
    """
    import sys
    import time

    K = model.context_len
    N = len(data)
    padded = bytes([0] * K) + data

    # 1. Build all context windows [N, K]
    contexts = [list(padded[i : i + K]) for i in range(N)]
    ctx_arr = np.array(contexts, dtype=np.int64)

    # 2. Batched GPU inference to predict all byte probability distributions in parallel
    all_probs = []
    t_start = time.time()
    with torch.no_grad():
        for b in range(0, N, batch_size):
            end_idx = min(b + batch_size, N)
            bx = torch.tensor(ctx_arr[b:end_idx], device=device)
            logits = model(bx)  # [B, K, 256]
            # Take prediction from the last position of the context window
            last_logits = logits[:, -1, :]
            probs = last_logits.softmax(dim=-1).numpy()
            all_probs.extend(probs)

            if show_progress and (end_idx == N or end_idx % (batch_size * 2) == 0):
                pct = (end_idx / N) * 100.0
                elapsed = time.time() - t_start
                rate = end_idx / max(1e-4, elapsed)
                rem = (N - end_idx) / max(1e-4, rate)
                bar_len = 25
                filled = int(bar_len * (end_idx / N))
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r⚡ Compressing: [{bar}] {pct:5.1f}% ({end_idx:,}/{N:,} bytes) | {rate:,.0f} B/s | ETA: {rem:4.1f}s"
                )
                sys.stdout.flush()

    if show_progress:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # 3. Arithmetic Range Encode
    payload = RangeCoder.encode(data, all_probs)

    # 4. Binary header: 4-byte Magic 'VTC8' + 4-byte Original Length
    magic = b"VTC8"
    header = magic + struct.pack(">I", N)
    return header + payload


def decompress_text(
    model: UniversalQATTransformer,
    compressed_bytes: bytes,
    device: str = "vk:0",
    show_progress: bool = True,
) -> bytes:
    """
    Decompresses binary payload back into original bytes in pure Python on Vulkan GPU.
    """
    import sys
    import time

    magic = compressed_bytes[:4]
    if magic != b"VTC8":
        raise ValueError(f"Invalid compressed header magic: {magic}")

    N = struct.unpack(">I", compressed_bytes[4:8])[0]
    payload = compressed_bytes[8:]
    K = model.context_len

    # Range decoder stream
    stream = bytearray(payload)
    low = 0
    range_ = 0xFFFFFFFF
    code = 0
    stream_idx = 0

    for _ in range(4):
        b = stream[stream_idx] if stream_idx < len(stream) else 0
        stream_idx += 1
        code = (code << 8) | b

    decoded = bytearray([0] * K)
    out_bytes = bytearray()

    t_start = time.time()
    with torch.no_grad():
        for i in range(N):
            ctx = list(decoded[i : i + K])
            ctx_tensor = torch.tensor(np.array([ctx], dtype=np.int64), device=device)
            logits = model(ctx_tensor)
            probs = logits[:, -1, :].softmax(dim=-1).numpy()[0]

            # Integer frequency scaling
            total_count = 1 << 14
            counts = np.maximum(1, (probs * (total_count - 256)).astype(np.int32))
            diff = total_count - np.sum(counts)
            counts[0] += diff

            cum = np.zeros(257, dtype=np.uint32)
            cum[1:] = np.cumsum(counts)

            range_ //= total_count
            count_val = (code - low) // range_

            sym = int(np.searchsorted(cum, count_val, side="right") - 1)
            sym = max(0, min(255, sym))

            sym_low = int(cum[sym])
            sym_high = int(cum[sym + 1])

            low += sym_low * range_
            range_ *= sym_high - sym_low

            while (low ^ (low + range_)) < RangeCoder.TOP or (
                range_ < RangeCoder.BOTTOM and ((range_ := -low & (RangeCoder.BOTTOM - 1)), True)
            ):
                b = stream[stream_idx] if stream_idx < len(stream) else 0
                stream_idx += 1
                code = ((code << 8) | b) & 0xFFFFFFFF
                low = (low << 8) & 0xFFFFFFFF
                range_ = (range_ << 8) & 0xFFFFFFFF

            decoded.append(sym)
            out_bytes.append(sym)

            if show_progress and (i + 1 == N or (i + 1) % 64 == 0):
                pct = ((i + 1) / N) * 100.0
                elapsed = time.time() - t_start
                rate = (i + 1) / max(1e-4, elapsed)
                rem = (N - (i + 1)) / max(1e-4, rate)
                bar_len = 25
                filled = int(bar_len * ((i + 1) / N))
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r🔓 Decompressing: [{bar}] {pct:5.1f}% ({i + 1:,}/{N:,} bytes) | {rate:,.0f} B/s | ETA: {rem:4.1f}s"
                )
                sys.stdout.flush()

    if show_progress:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return bytes(out_bytes)


def main():
    parser = argparse.ArgumentParser(description="Universal Q8 QAT Neural Text Codec")
    parser.add_argument("-c", "--compress", type=str, help="Input file to compress")
    parser.add_argument("-d", "--decompress", type=str, help="Input file to decompress")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output file path")
    parser.add_argument("--weights", type=str, default=None, help="Custom weights path")
    parser.add_argument("--device", type=str, default="vk:0", help="Vulkan device (e.g. vk:0)")
    args = parser.parse_args()

    model = load_universal_model(weights_path=args.weights, device=args.device)

    if args.compress:
        with open(args.compress, "rb") as f:
            data = f.read()
        print(
            f"📄 Compressing {args.compress} ({len(data):,} bytes) on {args.device} (Zero per-file training)..."
        )
        t0 = time.time()
        comp = compress_text(model, data, device=args.device)
        dt = time.time() - t0
        with open(args.output, "wb") as f:
            f.write(comp)
        ratio = len(comp) / len(data) * 100
        bpc = (len(comp) * 8) / len(data)
        throughput = len(data) / dt / 1024
        print(
            f"✅ Compressed to {args.output}: {len(comp):,} bytes ({ratio:.2f}%, {bpc:.2f} b/B) in {dt:.2f}s ({throughput:.1f} KB/s)"
        )

    elif args.decompress:
        with open(args.decompress, "rb") as f:
            comp_data = f.read()
        print(f"📄 Decompressing {args.decompress} ({len(comp_data):,} bytes) on {args.device}...")
        t0 = time.time()
        restored = decompress_text(model, comp_data, device=args.device)
        dt = time.time() - t0
        with open(args.output, "wb") as f:
            f.write(restored)
        print(f"✅ Decompressed to {args.output}: {len(restored):,} bytes in {dt:.2f}s")


if __name__ == "__main__":
    main()
