"""Fast, correct 1-D convolutions for Kokoro on gfx1151 (Strix Halo).

With cuDNN/MIOpen off (MIOpen InstanceNorm is broken on gfx1151, and MIOpen's 1-D convs return wrong values once the
sequence is longer than ~2k samples) PyTorch falls back to im2col + a tiny-tile GEMM: ~80 % of Kokoro's GPU time.

Here a k-tap conv is k shifted GEMMs done channels-last:  y^T = sum_j x^T[j*d : j*d+L] @ W_j^T.  On this GPU the
[L, Cin] @ [Cin, Cout] layout runs 3-5x faster than [Cout, Cin] @ [Cin, L] (hipBLASLt picks a proper tile), and no
im2col buffer is built. ConvTranspose1d (dense or depthwise) is a GEMM / broadcast-multiply followed by an
overlap-add (F.fold). Weights must be static: call ``install(model)`` after removing weight norm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_conv1d_fwd = nn.Conv1d.forward
_convT1d_fwd = nn.ConvTranspose1d.forward


def _taps(self):
    w = self.weight
    c = getattr(self, "_fc_taps", None)
    if c is None or c[0] != w.data_ptr():
        c = (w.data_ptr(), [w[:, :, j].t().contiguous() for j in range(w.shape[-1])])   # [Cin, Cout] each
        self._fc_taps = c
    return c[1]


def _dwconv1d(self, x):
    """Depthwise (groups == Cin == Cout): k shifted broadcast multiply-adds, no MIOpen."""
    w = self.weight[:, 0]                             # [C, k]
    k, d, p = w.shape[-1], self.dilation[0], self.padding[0]
    if p:
        x = F.pad(x, (p, p))
    L = x.shape[-1] - d * (k - 1)
    y = x[..., :L] * w[:, 0, None]
    for j in range(1, k):
        y.addcmul_(x[..., j * d: j * d + L], w[:, j, None])
    if self.bias is not None:
        y += self.bias[:, None]
    return y


def _conv1d(self, x):
    if (self.stride[0] == 1 and x.dim() == 3 and x.is_cuda and self.padding_mode == "zeros"
            and not isinstance(self.padding, str) and self.groups > 1
            and self.groups == self.in_channels == self.out_channels):
        return _dwconv1d(self, x)
    if (self.groups != 1 or self.stride[0] != 1 or x.dim() != 3 or x.shape[0] != 1 or not x.is_cuda
            or self.padding_mode != "zeros" or isinstance(self.padding, str)):
        return _conv1d_fwd(self, x)
    taps = _taps(self)
    k, d, p = len(taps), self.dilation[0], self.padding[0]
    xt = x[0].t()                                     # [L, Cin] view
    if p:
        xt = F.pad(xt, (0, 0, p, p))
    xt = xt.contiguous()
    L = xt.shape[0] - d * (k - 1)
    if self.bias is not None:
        y = torch.addmm(self.bias, xt[:L], taps[0])
    else:
        y = xt[:L] @ taps[0]
    for j in range(1, k):
        y.addmm_(xt[j * d: j * d + L], taps[j])
    return y.t().unsqueeze(0)                         # [1, Cout, L] (channels-last storage)


def _convT1d(self, x, output_size=None):
    if self.dilation[0] != 1 or x.dim() != 3 or not x.is_cuda or output_size is not None:
        return _convT1d_fwd(self, x, output_size)
    w = self.weight                                   # [Cin, Cout/groups, k]
    cin, cpg, k = w.shape
    s, p, op = self.stride[0], self.padding[0], self.output_padding[0]
    B, _, L = x.shape
    if self.groups == 1:
        cout = cpg
        cols = torch.matmul(w.reshape(cin, cout * k).t(), x)               # [B, Cout*k, L]
    elif self.groups == cin and cpg == 1:             # depthwise
        cout = cin
        cols = (x[:, :, None, :] * w[:, 0, :, None]).reshape(B, cin * k, L)
    else:
        return _convT1d_fwd(self, x, output_size)
    full = (L - 1) * s + k
    y = F.fold(cols, output_size=(1, full + op), kernel_size=(1, k), stride=(1, s)).view(B, cout, full + op)
    y = y[..., p: full + op - p]
    if self.bias is not None:
        y = y + self.bias[:, None]
    return y


def install(model=None):
    """Patch Conv1d / ConvTranspose1d globally; if a model is given, strip its weight norm first (static weights)."""
    if model is not None:
        for m in model.modules():
            for fn in (nn.utils.remove_weight_norm,):
                try:
                    fn(m)
                except (ValueError, AttributeError):
                    pass
            if hasattr(m, "parametrizations") and "weight" in getattr(m, "parametrizations", {}):
                nn.utils.parametrize.remove_parametrizations(m, "weight")
    nn.Conv1d.forward = _conv1d
    nn.ConvTranspose1d.forward = _convT1d
