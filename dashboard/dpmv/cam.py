"""Grad-CAM++ on the last ViT block (same target layer as the thesis figures:
vit.blocks[-1].norm1). Written out so the app needs no extra package; the maths follows
pytorch-grad-cam's GradCAMPlusPlus."""
import cv2
import numpy as np
import torch


def _tokens_to_map(t, grid=14):
    t = t[:, -grid * grid:, :]
    return t.reshape(t.size(0), grid, grid, t.size(2)).permute(0, 3, 1, 2)    # (B,C,14,14)


def gradcam_pp(model, x, task, class_idx, size=224):
    """x: (1,3,H,W). Returns a heat map in [0,1], shape (size, size)."""
    store = {}
    layer = model.vit.blocks[-1].norm1
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__('act', o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__('grad', go[0]))
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x, task=task)
            logits[0, class_idx].backward()
    finally:
        h1.remove(); h2.remove()
    A = _tokens_to_map(store['act'].detach()).cpu().numpy()
    G = _tokens_to_map(store['grad'].detach()).cpu().numpy()
    g2, g3 = G ** 2, G ** 3
    sum_a = A.sum(axis=(2, 3))
    aij = g2 / (2 * g2 + sum_a[:, :, None, None] * g3 + 1e-7)
    aij = np.where(G != 0, aij, 0)
    w = (np.maximum(G, 0) * aij).sum(axis=(2, 3))
    cam = np.maximum((w[:, :, None, None] * A).sum(axis=1), 0)[0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-7)
    return cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)


def overlay(img01, cam, alpha=0.45):
    """img01: (H,W,3) float [0,1]; returns uint8 RGB with a soft magma-like colour map."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = (1 - alpha) * img01 + alpha * heat
    return np.uint8(255 * np.clip(out, 0, 1))
