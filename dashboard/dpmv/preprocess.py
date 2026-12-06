"""Input pipelines, identical to the training notebook's val/test transforms for A15."""
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

val_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def crop_retina_border(img, tol=7):
    """Cut the black background around the fundus and pad to a square (BGR array)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    keep = gray > tol
    if keep.sum() < 0.05 * keep.size:
        return img
    rows = np.where(keep.any(axis=1))[0]
    cols = np.where(keep.any(axis=0))[0]
    img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def crop_retina_pil(img_pil):
    img = cv2.cvtColor(np.array(img_pil.convert('RGB')), cv2.COLOR_RGB2BGR)
    return Image.fromarray(cv2.cvtColor(crop_retina_border(img), cv2.COLOR_BGR2RGB))


def main_input(img_pil, task):
    """PIL image -> (model tensor (3,224,224), display image 224x224 RGB float in [0,1]).
    A15 uses no contrast enhancement; retina images only get the border crop."""
    img = img_pil.convert('RGB')
    if task == 'retina':
        img = crop_retina_pil(img)
    x = val_transform(img)
    disp = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return x, disp
