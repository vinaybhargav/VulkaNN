import pytest
import numpy as np
import vulkann as torch
import vulkann.nn as nn
import vulkann.optim as optim
from test_settings import PREFERRED_VK_DEVICE as VK_DEV


def test_linear_layer():
    layer = nn.Linear(10, 5).to(VK_DEV)
    x = torch.randn(4, 10, device=VK_DEV)
    y = layer(x)
    assert y.shape == (4, 5)
    assert y.device == torch.device(VK_DEV)


def test_conv2d_layer():
    conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1).to(VK_DEV)
    x = torch.randn(2, 3, 32, 32, device=VK_DEV, requires_grad=True)
    out = conv(x)
    assert out.shape == (2, 16, 32, 32)
    loss = out.sum()
    loss.backward()
    assert conv.weight.grad is not None
    assert x.grad is not None


def test_cross_entropy_and_adam():
    model = nn.Sequential(nn.Linear(20, 10), nn.ReLU(), nn.Linear(10, 3)).to(VK_DEV)

    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(8, 20, device=VK_DEV)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], device=VK_DEV)

    initial_loss = criterion(model(x), y).item()

    for _ in range(5):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    final_loss = criterion(model(x), y).item()
    assert final_loss < initial_loss
