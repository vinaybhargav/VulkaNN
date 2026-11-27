import os
import hashlib
import pytest
import vultorch
from examples.universal_compressor.codec import (
    load_universal_model,
    compress_text,
    decompress_text,
)


def _vk_devices():
    if not vultorch.vulkan.is_available():
        return []
    return [f"vk:{i}" for i in range(vultorch.vulkan.device_count())]


@pytest.mark.parametrize("device", _vk_devices())
def test_universal_qat_codec_unseen_text_lossless(device):
    """
    Verifies that the pre-trained 1.25M Q8 QAT Universal Codec compresses and
    decompresses completely unseen text with zero per-file training, achieving
    a 100% bit-exact SHA-256 match on Vulkan GPUs.
    """
    weights_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "examples",
        "universal_compressor",
        "universal_model_q8.safetensors",
    )
    if not os.path.exists(weights_path):
        pytest.skip("Pre-trained universal_model_q8.safetensors not generated yet.")

    model = load_universal_model(weights_path=weights_path, device=device)

    # Completely unseen test payload
    unseen_payload = (
        b"VulTorch: 100% Khronos Vulkan + Slang deep learning framework. "
        b"Testing zero per-file training universal Q8 QAT compression! "
        b"Deterministic integer dot products and range coding verification. "
        b"Values: 0123456789, Symbols: !@#$%^&*()_+-=[]{}|;':\",./<>? "
    ) * 2

    orig_sha256 = hashlib.sha256(unseen_payload).hexdigest()

    # 1. Compress
    compressed = compress_text(model, unseen_payload, device=device)
    assert len(compressed) > 0
    assert compressed[:4] == b"VTC8"

    # 2. Decompress
    restored = decompress_text(model, compressed, device=device)

    # 3. Bit-exact verification
    assert len(restored) == len(unseen_payload)
    restored_sha256 = hashlib.sha256(restored).hexdigest()
    assert restored_sha256 == orig_sha256
    assert restored == unseen_payload
