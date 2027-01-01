"""
Centralized test configuration for VulkaNN.

Single-GPU tests default to ``vk:1`` (discrete GPU / MX450) when multiple
Vulkan devices are available so ``vk:0`` (display iGPU) is not bottlenecked.
Multi-GPU and multi-vendor parity tests explicitly exercise all available
devices via ``GPU_DEVICES`` and ``ALL_DEVICES``.
"""

import vulkann as torch


def get_preferred_vk_device() -> str:
    """Return 'vk:1' when 2+ GPUs exist, 'vk:0' on 1 GPU, or 'cpu'."""
    count = torch.vulkan.device_count()
    if count >= 2:
        return "vk:1"
    if count == 1:
        return "vk:0"
    return "cpu"


PREFERRED_VK_DEVICE: str = get_preferred_vk_device()
SECONDARY_VK_DEVICE: str = "vk:0" if torch.vulkan.device_count() >= 1 else "cpu"
GPU_DEVICES: list[str] = [f"vk:{i}" for i in range(torch.vulkan.device_count())]
ALL_DEVICES: list[str] = ["cpu", *GPU_DEVICES]
SINGLE_GPU_PARITY_DEVICES: list[str] = (
    ["cpu", PREFERRED_VK_DEVICE] if torch.vulkan.device_count() >= 1 else ["cpu"]
)
