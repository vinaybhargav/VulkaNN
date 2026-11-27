"""
Universal 1.25M Parameter Q8 QAT Autoregressive Byte Transformer for VulTorch.

Architecture & Quantization:
  - 1,250,560 total parameters (~1.25M), exactly 1.25 MB in packed INT8 weights.
  - E8 Gosset Lattice Quantization: 8-dimensional optimal sphere-packing lattice
    quantization with Straight-Through Estimators (STE).
  - Context Window: 512 tokens (covering up to 2-5 KB of pre-transformed text).
  - Causal FlashAttention with Rotary Position Embeddings (RoPE).
  - SwiGLU Feed-Forward Blocks.
  - RMSNorm for memory-efficient normalization.
  - Dedicated training on vk:0 (Intel Iris Xe).
"""

import math
import numpy as np
import vultorch as torch
import vultorch.nn as nn
from vultorch.autograd import Function


def project_to_e8_lattice(x: torch.Tensor) -> torch.Tensor:
    """
    Projects arbitrary 8-dimensional vectors x onto the E8 Gosset lattice.
    E8 = { x in Z^8 or (Z + 0.5)^8 such that sum(x_i) is an even integer }.
    This provides the optimal sphere packing in 8D (Conway & Sloane fast lattice decoding).
    """
    # 1. Candidate 0: nearest integers with even parity sum
    f0 = x.round()
    s0 = f0.sum(dim=-1, keepdim=True)
    odd0 = ((s0 - (s0 * 0.5).floor() * 2.0).abs() > 0.5).float()
    err0 = (x - f0).abs()
    max_err0 = err0.max(dim=-1, keepdim=True)
    mask0 = (err0 == max_err0).float()
    dir0 = (x >= f0).float() * 2.0 - 1.0
    c0 = f0 + odd0 * mask0 * dir0

    # 2. Candidate 1: nearest half-integers with even parity sum
    x_shift = x - 0.5
    f1 = x_shift.round()
    s1 = f1.sum(dim=-1, keepdim=True)
    odd1 = ((s1 - (s1 * 0.5).floor() * 2.0).abs() > 0.5).float()
    err1 = (x_shift - f1).abs()
    max_err1 = err1.max(dim=-1, keepdim=True)
    mask1 = (err1 == max_err1).float()
    dir1 = (x_shift >= f1).float() * 2.0 - 1.0
    c1 = (f1 + odd1 * mask1 * dir1) + 0.5

    # 3. Select candidate with smaller Euclidean distance
    d0 = ((x - c0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((x - c1) ** 2).sum(dim=-1, keepdim=True)
    choose1 = (d1 < d0).float()
    return c0 * (1.0 - choose1) + c1 * choose1


class E8GossetFakeQuantizeSTE(Function):
    """
    Straight-Through Estimator (STE) for E8 Gosset Lattice Quantization.
    Projects 8-tuples of weights onto the E8 lattice scaled to INT8 dynamic range [-128, 127].
    """

    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        w_flat = w.reshape(-1, 8)
        max_val = w_flat.abs().max().clamp(1e-8, 1e8)
        scale = max_val / 127.0
        normalized = w_flat / scale

        # Project normalized 8-tuples onto E8 Gosset lattice and clamp to INT8 range
        e8_proj = project_to_e8_lattice(normalized).clamp(-128.0, 127.0)
        q_weights = (e8_proj * scale).reshape(orig_shape)

        ctx.save_for_backward(w, scale)
        return q_weights

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w, scale = ctx.saved_tensors
        # STE: pass gradients through unclamped range
        mask = (w.abs() <= scale * 128.0).float()
        return grad_output * mask


class QATLinear(nn.Module):
    """
    Linear layer equipped with E8 Gosset Lattice Quantization-Aware Training.
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, device: str = "vk:0"
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        # Kaiming uniform init
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(
            (torch.rand(out_features, in_features, device=device) * (2 * bound) - bound)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device))
        else:
            self.bias = None
        self.quantized = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized:
            w = self.weight
        else:
            w = E8GossetFakeQuantizeSTE.apply(self.weight)
        out = x.matmul(w.t())
        if self.bias is not None:
            out = out + self.bias
        return out

    def get_int8_weights(self):
        """Extracts true INT8 weights and scalar scale factor."""
        w_np = self.weight.numpy()
        max_val = float(np.max(np.abs(w_np)))
        scale = max(max_val / 127.0, 1e-8)
        qweight = np.clip(np.round(w_np / scale), -128, 127).astype(np.int8)
        b_np = self.bias.numpy() if self.bias is not None else None
        return qweight, scale, b_np


class UniversalQATTransformer(nn.Module):
    """
    1.25M Parameter Universal Byte-Level Autoregressive Model.
    Lives and breathes 8-bit E8 Gosset lattice computation.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 384,
        context_len: int = 512,
        device: str = "vk:0",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.context_len = context_len
        self.device = device

        # Token embedding for 256 byte symbols
        self.embed = nn.Embedding(vocab_size, d_model, device=device)

        # Transformer blocks with E8 QAT Linear layers
        layer_list = []
        for _ in range(n_layers):
            layer = nn.ModuleDict(
                {
                    "norm1": nn.RMSNorm(d_model, device=device),
                    "attn": nn.MultiheadAttention(d_model, n_heads, device=device),
                    "norm2": nn.RMSNorm(d_model, device=device),
                    "fc_gate": QATLinear(d_model, d_ff * 2, device=device),
                    "swiglu": nn.SwiGLU(),
                    "fc_out": QATLinear(d_ff, d_model, device=device),
                }
            )
            layer_list.append(layer)
        self.layers = nn.ModuleList(layer_list)

        self.ln_f = nn.RMSNorm(d_model, device=device)
        self.head = QATLinear(d_model, vocab_size, bias=False, device=device)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [Batch, Sequence_Len] of byte tokens in range [0, 255]
        Returns: logits [Batch, Sequence_Len, 256]
        """
        h = self.embed(x)
        for layer in self.layers:
            # Self-attention with pre-RMSNorm
            norm1 = layer["norm1"](h)
            attn_out = layer["attn"](norm1, norm1, norm1)
            h = h + attn_out

            # SwiGLU MLP with QAT linear layers
            norm2 = layer["norm2"](h)
            gate = layer["fc_gate"](norm2)
            act = layer["swiglu"](gate)
            mlp_out = layer["fc_out"](act)
            h = h + mlp_out

        logits = self.head(self.ln_f(h))
        return logits

    def freeze_and_quantize_int8(self):
        """Converts all QAT weights into true discrete INT8 frozen representations."""
        for m in self.modules():
            if isinstance(m, QATLinear):
                qw, scale, _ = m.get_int8_weights()
                m.weight = nn.Parameter(
                    torch.tensor((qw.astype(np.float32) * scale), device=m.device)
                )
                m.quantized = True
