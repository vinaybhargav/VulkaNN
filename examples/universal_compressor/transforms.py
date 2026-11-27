"""
Lossless Transform Pipeline: Burrows-Wheeler Transform (BWT), Move-To-Front (MTF),
and Zero-Run-Length-Encoding (RLE) for VulTorch Neural Compression.

Guarantees 100% bit-exact lossless roundtrips.
"""

from typing import Tuple


def bwt_encode(data: bytes, block_size: int = 65536) -> Tuple[bytes, list]:
    """
    Applies Burrows-Wheeler Transform in blocks for O(N log N) scaling and low memory.
    Returns:
        transformed_bytes: Permuted bytes.
        primary_indices: List of primary indices (1 per block) for exact inverse BWT.
    """
    n = len(data)
    if n == 0:
        return b"", []

    transformed_chunks = []
    primary_indices = []

    for start in range(0, n, block_size):
        chunk = data[start : start + block_size]
        m = len(chunk)
        if m == 1:
            transformed_chunks.append(chunk)
            primary_indices.append(0)
            continue

        # Double chunk for circular rotations
        doubled = chunk + chunk
        # Suffix array ordering of cyclic shifts
        indices = sorted(range(m), key=lambda i: doubled[i : i + m])
        primary = indices.index(0)
        last_col = bytes(chunk[(i - 1) % m] for i in indices)

        transformed_chunks.append(last_col)
        primary_indices.append(primary)

    return b"".join(transformed_chunks), primary_indices


def bwt_decode(transformed: bytes, primary_indices: list, block_size: int = 65536) -> bytes:
    """
    Inverts the Burrows-Wheeler Transform using LF-mapping.
    Guarantees 100% exact bit-level reconstruction.
    """
    n = len(transformed)
    if n == 0:
        return b""

    recovered_chunks = []
    chunk_idx = 0

    for start in range(0, n, block_size):
        chunk = transformed[start : start + block_size]
        primary = primary_indices[chunk_idx]
        chunk_idx += 1
        m = len(chunk)
        if m == 1:
            recovered_chunks.append(chunk)
            continue

        # 1. LF mapping table
        counts = [0] * 256
        lf = [0] * m
        for i, b in enumerate(chunk):
            lf[i] = counts[b]
            counts[b] += 1

        cum = [0] * 257
        for c in range(256):
            cum[c + 1] = cum[c] + counts[c]

        # 2. Reconstruct backwards
        out = bytearray(m)
        curr = primary
        for i in range(m - 1, -1, -1):
            b = chunk[curr]
            out[i] = b
            curr = cum[b] + lf[curr]

        recovered_chunks.append(bytes(out))

    return b"".join(recovered_chunks)


def mtf_encode(data: bytes) -> bytes:
    """
    Move-To-Front (MTF) transform.
    Transforms locally clustered symbol runs into small integers (dominated by 0).
    """
    alphabet = list(range(256))
    out = bytearray(len(data))
    for i, b in enumerate(data):
        idx = alphabet.index(b)
        out[i] = idx
        alphabet.pop(idx)
        alphabet.insert(0, b)
    return bytes(out)


def mtf_decode(data: bytes) -> bytes:
    """
    Inverse Move-To-Front (MTF) transform.
    """
    alphabet = list(range(256))
    out = bytearray(len(data))
    for i, idx in enumerate(data):
        b = alphabet[idx]
        out[i] = b
        alphabet.pop(idx)
        alphabet.insert(0, b)
    return bytes(out)


def rle_encode(data: bytes) -> bytes:
    """
    Zero-Run Length Encoding.
    Collapses consecutive runs of zeros (common after MTF) into (0, count) pairs.
    Non-zero bytes are stored verbatim.
    """
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0:
            count = 0
            while i < n and data[i] == 0 and count < 255:
                count += 1
                i += 1
            out.append(0)
            out.append(count)
        else:
            out.append(b)
            i += 1
    return bytes(out)


def rle_decode(data: bytes) -> bytes:
    """
    Inverse Zero-Run Length Encoding.
    """
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0:
            count = data[i + 1]
            out.extend([0] * count)
            i += 2
        else:
            out.append(b)
            i += 1
    return bytes(out)


def forward_transforms(data: bytes, block_size: int = 65536) -> Tuple[bytes, list]:
    """
    Full pipeline: Raw Bytes -> BWT -> MTF -> RLE.
    Returns:
        transformed_bytes: Dense, low-entropy token stream.
        primary_indices: BWT primary indices needed for exact reversal.
    """
    bwt_bytes, primary_indices = bwt_encode(data, block_size=block_size)
    mtf_bytes = mtf_encode(bwt_bytes)
    rle_bytes = rle_encode(mtf_bytes)
    return rle_bytes, primary_indices


def inverse_transforms(rle_bytes: bytes, primary_indices: list, block_size: int = 65536) -> bytes:
    """
    Full inverse pipeline: RLE -> MTF -> BWT -> Exact Raw Bytes.
    """
    mtf_bytes = rle_decode(rle_bytes)
    bwt_bytes = mtf_decode(mtf_bytes)
    raw_bytes = bwt_decode(bwt_bytes, primary_indices, block_size=block_size)
    return raw_bytes
