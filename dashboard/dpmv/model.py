"""
DualPath Mamba-ViT (main model, configuration A15) for inference.

Same layer names and shapes as the training notebook (Cell 5, `DualPathMambaViT`), so the EMA
weights of MAIN_best_ema.pt load with strict=True. Only the Mamba block is swapped for the
pure-PyTorch `MambaRef`, which needs no CUDA.
"""
import torch
import torch.nn as nn
import timm

from .mamba_ref import MambaRef

IMG_SIZE, PATCH, EMBED_DIM, NUM_HEADS = 224, 16, 768, 12
VIT_MODEL = 'vit_base_patch16_224'
SSM = dict(d_state=16, d_conv=4, expand=2)
NUM_CLASSES = {'skin': 7, 'retina': 5, 'kvasir': 8}


class SpectralCNNEncoder(nn.Module):
    def __init__(self, out_dim=EMBED_DIM, grid=IMG_SIZE // PATCH):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 192, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(192), nn.GELU(),
            nn.Conv2d(192, out_dim, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(out_dim), nn.GELU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(out_dim)
        self.grid = grid
        self.tok_pool = nn.AdaptiveAvgPool2d(grid)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid, out_dim))
        self.tok_norm = nn.LayerNorm(out_dim)

    def spectrum(self, x):
        x_f = torch.fft.rfft2(x.float(), norm='ortho')
        amp = torch.abs(x_f).mean(dim=1, keepdim=True)
        phase = torch.angle(x_f).mean(dim=1, keepdim=True)
        amp_s = torch.fft.irfft2(torch.complex(amp, torch.zeros_like(amp)),
                                 s=(x.shape[2], x.shape[3]), norm='ortho')
        pha_s = torch.fft.irfft2(torch.complex(torch.zeros_like(phase), phase),
                                 s=(x.shape[2], x.shape[3]), norm='ortho')
        return torch.cat([amp_s, pha_s], dim=1).to(x.dtype)

    def forward(self, x, return_tokens=False):
        feats = self.encoder(self.spectrum(x))
        z_f = self.norm(self.gap(feats).flatten(1))
        if not return_tokens:
            return z_f
        tok = self.tok_pool(feats).flatten(2).transpose(1, 2)
        return z_f, self.tok_norm(tok + self.pos_embed)


class FMCABlock(nn.Module):
    def __init__(self, d_model=EMBED_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba_fwd = MambaRef(d_model, **SSM)
        self.mamba_bwd = MambaRef(d_model, **SSM)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.gate_mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                      nn.Linear(d_model * 2, d_model))
        self.norm4 = nn.LayerNorm(d_model)

    def forward(self, t_v, t_f):
        tilde = self.norm1(self.proj(torch.cat([t_v, t_f], dim=-1)))
        x = tilde.float()
        m = self.mamba_fwd(x) + self.mamba_bwd(x.flip(1)).flip(1)
        m = self.norm2(m + x).to(tilde.dtype)
        attn_out, _ = self.cross_attn(t_v, t_f, t_f, need_weights=False)
        z = self.norm3(attn_out + m)
        return self.norm4(self.gate_mlp(z) + z)


class DualPathMambaViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model(VIT_MODEL, pretrained=False, num_classes=0, global_pool='')
        self.n_prefix = getattr(self.vit, 'num_prefix_tokens', 1)
        grid = self.vit.patch_embed.grid_size[0]
        self.spectral = SpectralCNNEncoder(out_dim=EMBED_DIM, grid=grid)
        self.fmca = FMCABlock(EMBED_DIM, NUM_HEADS)
        self.fuse_norm = nn.LayerNorm(EMBED_DIM)
        self.head_skin = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, NUM_CLASSES['skin']))
        self.head_retina = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, NUM_CLASSES['retina']))
        self.head_kvasir = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, NUM_CLASSES['kvasir']))
        self.drop = nn.Dropout(p=0.1)

    def forward_features(self, x):
        tokens = self.vit.forward_features(x)
        z_v, t_v = tokens[:, 0], tokens[:, self.n_prefix:]
        z_f, t_f = self.spectral(x, return_tokens=True)
        fused = self.fmca(t_v, t_f)
        z_star = self.fuse_norm(fused.mean(dim=1) + z_v)
        return z_v, z_f, z_star, fused

    def forward(self, x, task='both'):
        _, _, z_star, _ = self.forward_features(x)
        z_star = self.drop(z_star)
        heads = {'skin': self.head_skin, 'retina': self.head_retina, 'kvasir': self.head_kvasir}
        if task in heads:
            return heads[task](z_star)
        return tuple(h(z_star) for h in heads.values())


def load_main(path, device='cpu'):
    """Load MAIN weights. Accepts the training checkpoint (dict with 'ema') or the exported
    fp16 file (dict with 'state_dict'). Weights are cast to float32."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck.get('state_dict', ck.get('ema', ck)) if isinstance(ck, dict) else ck
    sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    m = DualPathMambaViT()
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()
