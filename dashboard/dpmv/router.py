"""Router: a small CNN that says which head of the main model an image belongs to
(skin / retina / GI) or rejects it (other)."""
import os
import torch
import torch.nn.functional as F
import timm
import torchvision.transforms as T

ROUTER_CLASSES = ['skin', 'retina', 'kvasir', 'other']


class Router:
    def __init__(self, path=None, device='cpu'):
        self.device = device
        if path is None:                     # demo mode: untrained network
            self.meta = dict(arch='mobilenetv3_large_100', classes=ROUTER_CLASSES, img_size=224,
                             temperature=1.0, tau=0.0, mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
            sd = None
        else:
            ck = torch.load(path, map_location='cpu', weights_only=False)
            sd = ck.pop('state_dict')
            self.meta = ck
            # The router separated the four image types perfectly on validation, so the fitted
            # temperature (0.019) and threshold (1.0) are degenerate. Use a fixed rule instead:
            # T = 0.5 (offsets the label-smoothing floor, so a clear decision shows ~99.8% and
            # ~0.1% for each other class) and accept an image when the top medical class has p >= 0.9.
            self.meta['temperature'] = float(os.environ.get('ROUTER_T', 0.5))
            self.meta['tau'] = float(os.environ.get('ROUTER_TAU', 0.9))
        self.classes = list(self.meta['classes'])
        self.net = timm.create_model(self.meta['arch'], pretrained=False, num_classes=len(self.classes))
        if sd is not None:
            self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        self.net.to(device).eval()
        s = self.meta['img_size']
        self.tf = T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(self.meta['mean'], self.meta['std'])])

    @torch.no_grad()
    def __call__(self, img_pil):
        """Returns (decision, probs dict). decision is a router class, or 'other' when the
        top probability is below the threshold tau tuned on the validation set."""
        x = self.tf(img_pil.convert('RGB')).unsqueeze(0).to(self.device)
        p = F.softmax(self.net(x) / self.meta['temperature'], dim=1)[0].cpu()
        probs = {c: float(p[i]) for i, c in enumerate(self.classes)}
        top = max(probs, key=probs.get)
        if top != 'other' and probs[top] < self.meta['tau']:
            top = 'other'
        return top, probs
