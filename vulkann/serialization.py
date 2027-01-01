"""
Safetensors and Checkpoint Serialization (vulkann.serialization)
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any

from . import _vulkann_backend as _backend
from .tensor import Device, Tensor, resolve_device

# Supported dtypes in safetensors
_DTYPE_TO_SAFETENSORS = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "BOOL",
}

_SAFETENSORS_TO_DTYPE = {v: k for k, v in _DTYPE_TO_SAFETENSORS.items()}


def save_safetensors(
    tensors: dict[str, Tensor],
    filepath: str | os.PathLike,
    metadata: dict[str, str] | None = None,
):
    """
    Saves a dict of tensors to safetensors binary format.
    Zero external dependencies.
    """
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata

    total_bytes = 0
    tensor_bytes_list = []

    for name, tensor in tensors.items():
        if not isinstance(tensor, Tensor):
            raise TypeError(f"Expected Tensor, got {type(tensor)}")
        t_cpu = tensor.cpu().contiguous()
        raw_data = t_cpu._native.raw_bytes()
        t_dtype = tensor.dtype
        st_dtype = _DTYPE_TO_SAFETENSORS.get(t_dtype, "F32")

        start_offset = total_bytes
        end_offset = total_bytes + len(raw_data)
        total_bytes = end_offset

        header[name] = {
            "dtype": st_dtype,
            "shape": list(tensor.shape),
            "data_offsets": [start_offset, end_offset],
        }
        tensor_bytes_list.append(raw_data)

    header_json = json.dumps(header).encode("utf-8")
    header_len = len(header_json)

    with open(filepath, "wb") as f:
        # Safetensors format: 8-byte uint64 little-endian header length, followed by header JSON, followed by raw buffer data
        f.write(struct.pack("<Q", header_len))
        f.write(header_json)
        f.writelines(tensor_bytes_list)


def load_safetensors(
    filepath: str | os.PathLike, device: str | Device | None = None
) -> dict[str, Tensor]:
    """
    Loads tensors from a safetensors binary file.
    """
    target_device = resolve_device(device)
    with open(filepath, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Corrupt safetensors file: {filepath}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_json = f.read(header_len).decode("utf-8")
        header = json.loads(header_json)

        # Base offset where raw data starts
        base_offset = 8 + header_len
        result: dict[str, Tensor] = {}

        for k, info in header.items():
            if k == "__metadata__":
                continue
            st_dtype = info["dtype"]
            shape = info["shape"]
            start_off, end_off = info["data_offsets"]
            byte_length = end_off - start_off

            f.seek(base_offset + start_off)
            raw = f.read(byte_length)

            vt_dtype = _SAFETENSORS_TO_DTYPE.get(st_dtype, "float32")
            native = _backend.NativeTensor.from_raw_bytes(
                raw, [int(d) for d in shape], target_device.device_id, vt_dtype
            )
            result[k] = Tensor(native, device=target_device)

        return result
