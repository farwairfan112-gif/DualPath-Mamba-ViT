"""
Pure-PyTorch Mamba block, weight-compatible with `mamba_ssm.Mamba` (v1 block, mamba-ssm 1.x/2.x).

The parameter names and shapes are the same as in mamba_ssm/modules/mamba_simple.py, so a
state_dict saved from a model that used the official CUDA kernels loads here with strict=True:

    in_proj.weight (2*d_inner, d_model)    conv1d.weight (d_inner, 1, d_conv)   conv1d.bias (d_inner)
    x_proj.weight  (dt_rank+2*d_state, d_inner)
    dt_proj.weight (d_inner, dt_rank)      dt_proj.bias (d_inner)
    A_log (d_inner, d_state)               D (d_inner)                          out_proj.weight (d_model, d_inner)

The forward pass follows the reference path of mamba_ssm (`selective_scan_ref`): causal depthwise
conv -> SiLU -> input-dependent (dt, B, C) -> discretised selective scan -> y * SiLU(z) -> out_proj.
It runs on CPU or GPU, in a plain Python loop over the sequence (196 tokens here, fast enough).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(u, delta, A, B, C, D, z, delta_bias):
    """u, delta, z: (b, d, l) | A: (d, n) | B, C: (b, n, l) | D, delta_bias: (d,)
    Same maths as mamba_ssm.ops.selective_scan_interface.selective_scan_ref with
    delta_softplus=True. Computed in float32."""
    dtype_in = u.dtype
    u, delta, z = u.float(), delta.float(), z.float()
    B, C = B.float(), C.float()
    delta = F.softplus(delta + delta_bias[..., None].float())
    b, d, l = u.shape
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))          # (b,d,l,n)
    deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)          # (b,d,l,n)
    x = u.new_zeros(b, d, A.shape[1])
    ys = []
    for i in range(l):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(torch.einsum('bdn,bn->bd', x, C[:, :, i]))
    y = torch.stack(ys, dim=2)                                         # (b,d,l)
    y = y + u * D.float()[None, :, None]
    y = y * F.silu(z)
    return y.to(dtype_in)


class MambaRef(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank='auto',
                 conv_bias=True, bias=False):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == 'auto' else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states):                                   # (b, l, d_model)
        b, l, _ = hidden_states.shape
        xz = self.in_proj(hidden_states).transpose(1, 2)               # (b, 2*d_inner, l)
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :l])                            # causal conv
        x_dbl = self.x_proj(x.transpose(1, 2))                         # (b, l, r+2n)
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (dt @ self.dt_proj.weight.t()).transpose(1, 2)            # (b, d_inner, l), bias added in scan
        A = -torch.exp(self.A_log.float())
        y = selective_scan(x, dt, A, Bm.transpose(1, 2), Cm.transpose(1, 2), self.D, z,
                           self.dt_proj.bias)
        return self.out_proj(y.transpose(1, 2))                        # (b, l, d_model)
