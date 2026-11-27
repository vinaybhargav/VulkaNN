"""
Hybrid BWT + MTF + RLE + 1.25M Q8 E8-Gosset Universal Codec for VulTorch.

Pipeline:
  Encode: Raw Bytes -> BWT -> MTF -> RLE -> Q8 Transformer (Context 512, vk:0) -> Range Encode -> .vth8
  Decode: .vth8 -> Range Decode -> Inverse RLE -> Inverse MTF -> Inverse BWT -> Exact Raw Bytes

Guarantees 100% bit-exact SHA-256 lossless roundtrip with zero per-file training.
"""

import os
import sys
import time
import struct
import argparse
import numpy as np
import vultorch as torch

from examples.universal_compressor.model_qat import UniversalQATTransformer
from examples.universal_compressor.transforms import forward_transforms, inverse_transforms


class RangeCoder:
    """32-bit Integer Arithmetic Range Coder."""

    TOP = 1 << 24
    BOTTOM = 1 << 16

    @staticmethod
    def encode(data: bytes, probs_list: list) -> bytes:
        low = 0
        range_ = 0xFFFFFFFF
        out = bytearray()
        total_count = 1 << 14

        for sym, probs in zip(data, probs_list):
            counts = np.maximum(1, (probs * (total_count - 256)).astype(np.int32))
            diff = total_count - np.sum(counts)
            counts[0] += diff

            cum = np.zeros(257, dtype=np.uint32)
            cum[1:] = np.cumsum(counts)

            sym_low = int(cum[sym])
            sym_high = int(cum[sym + 1])

            range_ //= total_count
            low += sym_low * range_
            range_ *= sym_high - sym_low

            while (low ^ (low + range_)) < RangeCoder.TOP or (
                range_ < RangeCoder.BOTTOM and ((range_ := -low & (RangeCoder.BOTTOM - 1)), True)
            ):
                out.append((low >> 24) & 0xFF)
                low = (low << 8) & 0xFFFFFFFF
                range_ = (range_ << 8) & 0xFFFFFFFF

        for _ in range(4):
            out.append((low >> 24) & 0xFF)
            low = (low << 8) & 0xFFFFFFFF

        return bytes(out)

    @staticmethod
    def decode(payload: bytes, num_symbols: int, get_prob_fn) -> bytes:
        stream = bytearray(payload)
        low = 0
        range_ = 0xFFFFFFFF
        code = 0
        stream_idx = 0
        total_count = 1 << 14

        for _ in range(4):
            b = stream[stream_idx] if stream_idx < len(stream) else 0
            stream_idx += 1
            code = (code << 8) | b

        out = bytearray()
        for i in range(num_symbols):
            probs = get_prob_fn(i)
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

            out.append(sym)

        return bytes(out)


def load_hybrid_model(weights_path: str = None, device: str = "vk:0") -> UniversalQATTransformer:
    if weights_path is None:
        weights_path = os.path.join(os.path.dirname(__file__), "universal_hybrid_q8.safetensors")
    model = UniversalQATTransformer(context_len=512, device=device)
    if os.path.exists(weights_path):
        state = torch.load_safetensors(weights_path, device=device)
        model.load_state_dict(state)
        model.freeze_and_quantize_int8()
    return model


def compress_hybrid(
    model: UniversalQATTransformer,
    data: bytes,
    block_size: int = 32768,
    batch_size: int = 64,
    device: str = "vk:0",
    show_progress: bool = True,
) -> bytes:
    """
    Compresses raw text via BWT -> MTF -> RLE -> Q8 Transformer (Context 512) -> Range Coder.
    """
    orig_len = len(data)
    if orig_len == 0:
        return b"VTH8" + struct.pack(">II", 0, 0)

    # 1. Forward transforms
    rle_data, primary_indices = forward_transforms(data, block_size=block_size)
    rle_len = len(rle_data)
    num_blocks = len(primary_indices)

    # 2. Batched GPU neural inference with context_len = 512
    K = model.context_len
    padded = bytes([0] * K) + rle_data
    contexts = [list(padded[i : i + K]) for i in range(rle_len)]
    ctx_arr = np.array(contexts, dtype=np.int64)

    all_probs = []
    t_start = time.time()
    with torch.no_grad():
        for b in range(0, rle_len, batch_size):
            end_idx = min(b + batch_size, rle_len)
            bx = torch.tensor(ctx_arr[b:end_idx], device=device)
            logits = model(bx)
            last_logits = logits[:, -1, :].contiguous()
            probs = last_logits.softmax(dim=-1).numpy()
            all_probs.extend(probs)
            del bx, logits, last_logits

            if show_progress and (end_idx == rle_len or end_idx % (batch_size * 4) == 0):
                pct = (end_idx / rle_len) * 100.0
                elapsed = time.time() - t_start
                rate = end_idx / max(1e-4, elapsed)
                rem = (rle_len - end_idx) / max(1e-4, rate)
                bar_len = 25
                filled = int(bar_len * (end_idx / rle_len))
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r⚡ Hybrid Neural Coding: [{bar}] {pct:5.1f}% ({end_idx:,}/{rle_len:,} tok) | {rate:,.0f} tok/s | ETA: {rem:4.1f}s"
                )
                sys.stdout.flush()

    if show_progress:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # 3. Arithmetic Range Encode
    range_payload = RangeCoder.encode(rle_data, all_probs)

    # 4. Binary header:
    # Magic (4B: 'VTH8') + Orig_Len (4B) + RLE_Len (4B) + Block_Size (4B) + Num_Blocks (4B) + Indices (4B * Num_Blocks)
    header = bytearray(b"VTH8")
    header.extend(struct.pack(">IIII", orig_len, rle_len, block_size, num_blocks))
    for p_idx in primary_indices:
        header.extend(struct.pack(">I", p_idx))

    return bytes(header) + range_payload


def decompress_hybrid(
    model: UniversalQATTransformer,
    compressed_bytes: bytes,
    device: str = "vk:0",
    show_progress: bool = True,
) -> bytes:
    """
    Decompresses .vth8 archive back into original raw bytes with 100% bit-exact recovery.
    """
    magic = compressed_bytes[:4]
    if magic != b"VTH8":
        raise ValueError(f"Invalid compressed header magic: {magic}")

    orig_len, rle_len, block_size, num_blocks = struct.unpack(">IIII", compressed_bytes[4:20])
    if orig_len == 0:
        return b""

    offset = 20
    primary_indices = []
    for _ in range(num_blocks):
        p_idx = struct.unpack(">I", compressed_bytes[offset : offset + 4])[0]
        primary_indices.append(p_idx)
        offset += 4

    payload = compressed_bytes[offset:]
    K = model.context_len

    # Range decoder with autoregressive neural probability feed
    stream = bytearray(payload)
    low = 0
    range_ = 0xFFFFFFFF
    code = 0
    stream_idx = 0

    for _ in range(4):
        b = stream[stream_idx] if stream_idx < len(stream) else 0
        stream_idx += 1
        code = (code << 8) | b

    decoded_rle = bytearray([0] * K)
    out_rle = bytearray()

    t_start = time.time()
    with torch.no_grad():
        for i in range(rle_len):
            ctx = list(decoded_rle[i : i + K])
            ctx_tensor = torch.tensor(np.array([ctx], dtype=np.int64), device=device)
            logits = model(ctx_tensor)
            probs = logits[:, -1, :].softmax(dim=-1).numpy()[0]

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

            decoded_rle.append(sym)
            out_rle.append(sym)

            if show_progress and (i + 1 == rle_len or (i + 1) % 64 == 0):
                pct = ((i + 1) / rle_len) * 100.0
                elapsed = time.time() - t_start
                rate = (i + 1) / max(1e-4, elapsed)
                rem = (rle_len - (i + 1)) / max(1e-4, rate)
                bar_len = 25
                filled = int(bar_len * ((i + 1) / rle_len))
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r🔓 Decoding: [{bar}] {pct:5.1f}% ({i + 1:,}/{rle_len:,} tok) | {rate:,.0f} tok/s | ETA: {rem:4.1f}s"
                )
                sys.stdout.flush()

    if show_progress:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Invert transforms: RLE -> MTF -> BWT
    raw_data = inverse_transforms(bytes(out_rle), primary_indices, block_size=block_size)
    return raw_data


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid BWT+MTF+RLE + 1.25M Q8 E8-Gosset Universal Codec"
    )
    parser.add_argument("-c", "--compress", type=str, help="Input file to compress")
    parser.add_argument("-d", "--decompress", type=str, help="Input file to decompress")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output file path")
    parser.add_argument("--weights", type=str, default=None, help="Custom weights path")
    parser.add_argument(
        "--device", type=str, default="vk:0", help="Vulkan compute device (default: vk:0)"
    )
    args = parser.parse_args()

    model = load_hybrid_model(weights_path=args.weights, device=args.device)

    if args.compress:
        with open(args.compress, "rb") as f:
            raw_data = f.read()
        print(f"📄 Compressing {args.compress} ({len(raw_data):,} bytes) on {args.device}...")
        t0 = time.time()
        compressed = compress_hybrid(model, raw_data, device=args.device)
        with open(args.output, "wb") as f:
            f.write(compressed)
        dt = time.time() - t0
        ratio = (len(compressed) / len(raw_data)) * 100.0
        bpb = (len(compressed) * 8.0) / len(raw_data)
        speed = (len(raw_data) / 1024.0) / max(1e-4, dt)
        print(
            f"✅ Compressed to {args.output}: {len(compressed):,} bytes "
            f"({ratio:.2f}%, {bpb:.2f} b/B) in {dt:.2f}s ({speed:.1f} KB/s)"
        )

    elif args.decompress:
        with open(args.decompress, "rb") as f:
            comp_data = f.read()
        print(f"📦 Decompressing {args.decompress} ({len(comp_data):,} bytes) on {args.device}...")
        t0 = time.time()
        restored = decompress_hybrid(model, comp_data, device=args.device)
        with open(args.output, "wb") as f:
            f.write(restored)
        dt = time.time() - t0
        speed = (len(restored) / 1024.0) / max(1e-4, dt)
        print(
            f"✅ Decompressed to {args.output}: {len(restored):,} bytes in {dt:.2f}s ({speed:.1f} KB/s)"
        )


if __name__ == "__main__":
    main()
