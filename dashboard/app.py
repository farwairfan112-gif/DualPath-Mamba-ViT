"""
DualPath Mamba-ViT — interactive dashboard
Upload an image, press "Analyze": the router decides skin / retina / GI / other, the
matching head of the joint model predicts, and Grad-CAM++ shows where the model looked.

Run locally:   python app.py          (opens http://127.0.0.1:7860)
Weights:       weights/dpmv_main_A15_fp16.pt and weights/router.pt, or set HF_WEIGHTS_REPO
               to a Hugging Face model repo that holds both files.
Research prototype. Not a medical device and not for diagnosis.
"""
import os
import time
import html
from pathlib import Path

import numpy as np
import torch
import gradio as gr

from dpmv.model import DualPathMambaViT, load_main
from dpmv.router import Router
from dpmv.preprocess import main_input
from dpmv.cam import gradcam_pp, overlay

# On a Hugging Face ZeroGPU Space the `spaces` package is present: analyze() then gets a GPU
# for each call. Everywhere else (laptop, CPU Space) the decorator does nothing.
try:
    import spaces
    GPU = spaces.GPU(duration=60)
except ImportError:
    GPU = lambda f: f

ROOT = Path(__file__).parent
WEIGHTS = ROOT / 'weights'
MAIN_FILE = os.environ.get('MAIN_WEIGHTS', 'dpmv_main_A15_fp16.pt')
ROUTER_FILE = os.environ.get('ROUTER_WEIGHTS', 'router.pt')
HF_REPO = os.environ.get('HF_WEIGHTS_REPO', '')          # e.g. "your-name/dualpath-mamba-vit"
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ── class names ──────────────────────────────────────────────────────────────
TASKS = {
    'skin': dict(title='Skin lesion', data='HAM10000 dermoscopy',
                 names=['Melanoma (MEL)', 'Melanocytic nevus (NV)', 'Basal cell carcinoma (BCC)',
                        'Actinic keratosis / IEC (AKIEC)', 'Benign keratosis (BKL)',
                        'Dermatofibroma (DF)', 'Vascular lesion (VASC)']),
    'retina': dict(title='Retinal fundus', data='APTOS 2019 diabetic retinopathy',
                   names=['No DR (grade 0)', 'Mild NPDR (grade 1)', 'Moderate NPDR (grade 2)',
                          'Severe NPDR (grade 3)', 'Proliferative DR (grade 4)']),
    'kvasir': dict(title='GI endoscopy', data='Kvasir-v2',
                   names=['Dyed lifted polyp', 'Dyed resection margin', 'Esophagitis', 'Normal cecum',
                          'Normal pylorus', 'Normal Z-line', 'Polyp', 'Ulcerative colitis']),
}
CHOICE_TO_TASK = {'Auto-detect': None, 'Skin': 'skin', 'Retina': 'retina', 'GI endoscopy': 'kvasir'}
ROUTER_NAMES = {'skin': 'Skin', 'retina': 'Retina', 'kvasir': 'GI', 'other': 'Other'}


# ── weights ──────────────────────────────────────────────────────────────────
def _find(fname):
    p = WEIGHTS / fname
    if p.exists():
        return p
    if HF_REPO:
        try:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(HF_REPO, fname))
        except Exception as e:                                   # noqa: BLE001
            print(f'[weights] could not download {fname} from {HF_REPO}: {e}')
    return None


main_path, router_path = _find(MAIN_FILE), _find(ROUTER_FILE)
DEMO = main_path is None or router_path is None
if main_path is not None:
    MODEL = load_main(main_path)
else:
    torch.manual_seed(0)
    MODEL = DualPathMambaViT().eval()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL = MODEL.to(DEVICE)
ROUTER = Router(router_path)
N_PARAMS = sum(p.numel() for p in MODEL.parameters()) / 1e6
print(f'[dashboard] main weights: {main_path} | router: {router_path} | demo mode: {DEMO}')



# ── icons (simple line drawings, stroke = currentColor) ─────────────────────
def _svg(body, size=28):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')

ICON = {
    'skin': _svg('<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/>'
                 '<path d="M8.4 9.2c.6-1.4 2.6-1.8 3.6-.6 1 1.1.4 3-1 3.4-1.5.5-3.2-1.1-2.6-2.8z" fill="currentColor" stroke="none" opacity=".55"/>'),
    'retina': _svg('<path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z"/>'
                   '<circle cx="12" cy="12" r="3.3"/><circle cx="12" cy="12" r="1" fill="currentColor"/>'),
    'gi': _svg('<path d="M9 3v3.2c0 1.4-1 2.3-2.2 3C4.9 10.4 4 12.2 4 14.4 4 18.1 6.9 21 10.6 21c3.9 0 7.4-2.6 8.6-6.4'
               '.6-1.9.1-3.6-1.4-4.5-1.3-.8-2.9-.4-3.8.8L12 13.6"/><path d="M13.5 3v2.5"/>'),
    'layers': _svg('<path d="m12 3 9 5-9 5-9-5 9-5z"/><path d="m3 13 9 5 9-5"/>'),
    'fast': _svg('<path d="M4 15a8 8 0 1 1 16 0"/><path d="m12 15 4.5-4.5"/><circle cx="12" cy="15" r="1.2" fill="currentColor"/>'),
    'shield': _svg('<path d="M12 3 5 6v5.5c0 4.4 3 8 7 9.5 4-1.5 7-5.1 7-9.5V6l-7-3z"/><path d="m9 12 2.2 2.2L15.5 10"/>'),
    'heat': _svg('<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="12" cy="12" r="4.5" opacity=".5"/>'
                 '<circle cx="12" cy="12" r="1.8" fill="currentColor"/>'),
    'cpu': _svg('<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/>'
                '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>'),
    'chart': _svg('<path d="M4 20V4"/><path d="M4 20h16"/><path d="M8 16v-4M12 16V8M16 16v-6"/>'),
}
TASK_ICON = {'skin': 'skin', 'retina': 'retina', 'kvasir': 'gi'}

# ── HTML pieces ──────────────────────────────────────────────────────────────
def _pct(p):
    """Percent text for the router bars: anything below 0.1% is shown as '<0.1%'."""
    v = 100 * float(p)
    return '<0.1%' if v < 0.1 else f'{v:.1f}%'


def _bar(label, p, strong=False):
    return (f'<div class="rbar"><span class="rbar-l{" strong" if strong else ""}">{html.escape(label)}</span>'
            f'<span class="rbar-t"><span class="rbar-f" style="width:{100*p:.1f}%"></span></span>'
            f'<span class="rbar-v">{_pct(p)}</span></div>')


def router_html(probs, chosen):
    rows = ''.join(_bar(ROUTER_NAMES[k], v, k == chosen) for k, v in probs.items())
    return f'<div class="router"><div class="card-h">Router</div>{rows}</div>'


def result_html(task, top_name, top_p, how, ms, rprobs):
    t = TASKS[task]
    conf = 'high' if top_p >= 0.8 else ('moderate' if top_p >= 0.5 else 'low')
    return f'''
<div class="card hero-res"><div class="res-grid"><div>
  <div class="pill"><span class="pill-i">{ICON[TASK_ICON[task]].replace('width="28" height="28"', 'width="18" height="18"')}</span>{t["title"]} <span class="pill-sub">· {how}</span></div>
  <div class="big">{html.escape(top_name)}</div>
  <div class="sub">{100*top_p:.1f}% probability · <span class="conf {conf}">{conf} confidence</span></div>
  <div class="meta">Head trained on {t["data"]} · {ms:.0f} ms on {"GPU" if torch.cuda.is_available() else "CPU"}</div>
</div>{router_html(rprobs, task)}</div></div>'''


def reject_html(probs):
    return f'''
<div class="card warn"><div class="res-grid"><div>
  <div class="big">Image not supported</div>
  <div class="sub">This does not look like a dermoscopy, retinal fundus or GI endoscopy image,
  so no prediction is shown.</div>
</div>{router_html(probs, "other")}</div></div>'''


EMPTY_HTML = f'''<div class="card empty">
<div class="empty-icons"><span>{ICON["skin"]}</span><span>{ICON["retina"]}</span><span>{ICON["gi"]}</span></div>
<div class="empty-t">Upload an image and press <b>Analyze</b></div>
<div class="meta">Dermoscopy, retinal fundus or GI endoscopy image</div></div>'''

READY_HTML = '''<div class="card empty ready"><div class="empty-t">Image loaded</div>
<div class="meta">Press <b>Analyze</b> to run the model.</div></div>'''


# ── inference ────────────────────────────────────────────────────────────────
@GPU
def analyze(img, mode, show_cam):
    hide = gr.update(value=None, visible=False)
    if img is None:
        return EMPTY_HTML, hide, hide
    t0 = time.time()
    forced = CHOICE_TO_TASK[mode]
    decision, rprobs = ROUTER(img)
    if decision == 'other':                      # rejected images stay rejected, even with a manual type
        return reject_html(rprobs), hide, hide
    task = forced or decision
    if not forced:
        how = f'auto-detected, {100*rprobs[task]:.0f}%'
    elif forced == decision:
        how = 'chosen by hand'
    else:
        how = f'chosen by hand, router says {ROUTER_NAMES[decision]}'

    x, disp = main_input(img, task)
    x = x.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p = torch.softmax(MODEL(x, task=task).float(), dim=1)[0].cpu().numpy()
    names = TASKS[task]['names']
    top = int(p.argmax())
    label = {names[i]: float(p[i]) for i in range(len(names))}

    cam_out = hide
    if show_cam:
        cam = gradcam_pp(MODEL, x, task, top)
        cam_out = gr.update(value=(np.uint8(disp * 255), overlay(disp, cam)), visible=True)
    ms = (time.time() - t0) * 1000
    return (result_html(task, names[top], float(p[top]), how, ms, rprobs),
            gr.update(value=label, visible=True), cam_out)


# ── theme + CSS ──────────────────────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.purple, secondary_hue=gr.themes.colors.pink,
    neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif'],
).set(
    body_background_fill='linear-gradient(180deg,#faf7ff 0%,#fff7fb 100%)',
    body_background_fill_dark='linear-gradient(180deg,#17131f 0%,#1d1520 100%)',
    block_shadow='0 4px 24px rgba(124,77,180,.08)',
    button_primary_background_fill='linear-gradient(90deg,#8e6bd8,#d77fb3)',
    button_primary_background_fill_hover='linear-gradient(90deg,#7d58cc,#cc6aa5)',
    button_primary_text_color='#ffffff',
)

CSS = (ROOT / 'assets' / 'style.css').read_text()

HERO = f'''
<div class="hero">
  <div class="eyebrow">MS thesis · medical image classification</div>
  <h1>DualPath <span>Mamba-ViT</span></h1>
  <p>One joint model for three diseases: skin lesions, diabetic retinopathy and GI findings.
  A spatial ViT path and a frequency (FFT) path are fused by a bidirectional Mamba + cross-attention block.</p>
  <div class="chips">
    <span class="chip">{N_PARAMS:.1f} M parameters</span>
    <span class="chip">60.8% fewer than 3 specialists</span>
    <span class="chip">Auto router: skin · retina · GI · other</span>
    <span class="chip">Grad-CAM++</span>
  </div>
  <div class="types">
    <div class="type"><span class="ti">{ICON["skin"]}</span><div><b>Skin lesions</b><span>Dermoscopy · 7 classes</span></div></div>
    <div class="type"><span class="ti">{ICON["retina"]}</span><div><b>Diabetic retinopathy</b><span>Fundus photo · grades 0–4</span></div></div>
    <div class="type"><span class="ti">{ICON["gi"]}</span><div><b>GI tract findings</b><span>Endoscopy · 8 classes</span></div></div>
  </div>
</div>'''

BENEFITS = f'''
<section class="site-sec">
  <h2>Why one model instead of three</h2>
  <p class="lead">Hospitals usually need a separate AI model for each kind of scan. DualPath Mamba-ViT
  reads all three image types with one shared network and a small head for each disease.</p>
  <div class="ben">
    <div><span class="bi">{ICON["layers"]}</span><b>One model, three diseases</b>
      <p>Skin cancer screening, diabetic retinopathy grading and GI endoscopy in a single network.</p></div>
    <div><span class="bi">{ICON["chart"]}</span><b>Specialist-level accuracy</b>
      <p>Within about one point of three separate ViT-Base models on every test set.</p></div>
    <div><span class="bi">{ICON["fast"]}</span><b>60.8% fewer parameters</b>
      <p>{N_PARAMS:.1f} M parameters instead of 257.4 M, and 12.8 ms per image on a T4 GPU.</p></div>
    <div><span class="bi">{ICON["shield"]}</span><b>Turns away the wrong images</b>
      <p>A router checks the image type first and refuses photos it was not built for.</p></div>
    <div><span class="bi">{ICON["heat"]}</span><b>Shows its reasoning</b>
      <p>Grad-CAM++ heat maps mark the part of the image that drove each prediction.</p></div>
    <div><span class="bi">{ICON["cpu"]}</span><b>Runs without a GPU</b>
      <p>The Mamba block runs as plain PyTorch here, with the same predictions as the CUDA version.</p></div>
  </div>
</section>'''

HOW = '''
<section class="site-sec">
  <h2>About the model</h2>
  <p class="lead">Most image models look only at pixels. DualPath Mamba-ViT also looks at the image's
  frequency content, where fine texture such as lesion borders and small vessels stands out.</p>
  <ol class="steps">
    <li><b>Router</b><span>A small MobileNetV3 decides whether the image is skin, retina, GI or
      something else. Anything else stops here.</span></li>
    <li><b>Spatial path</b><span>A ViT-Base splits the image into 196 patches and reads how they relate
      to each other.</span></li>
    <li><b>Frequency path</b><span>The image's Fourier amplitude and phase pass through a small CNN,
      giving 196 frequency tokens.</span></li>
    <li><b>Fusion and heads</b><span>A bidirectional Mamba block and cross-attention merge the two paths.
      Then the matching head answers: skin (7), retina (5) or GI (8).</span></li>
  </ol>
  <h3 class="sec">Held-out test results</h3>
  <table class="mt">
    <tr><th></th><th>Skin balanced accuracy</th><th>Retina QWK</th><th>GI balanced accuracy</th></tr>
    <tr class="me"><td>Joint model (this demo)</td><td>79.94%</td><td>0.912</td><td>94.62%</td></tr>
    <tr><td>3-fold cross-validation, mean ± SD</td><td>79.88 ± 1.19%</td><td>0.898 ± 0.006</td><td>94.45 ± 0.29%</td></tr>
    <tr><td>5-fold cross-validation, mean ± SD</td><td>80.73 ± 1.06%</td><td>0.894 ± 0.008</td><td>95.00 ± 0.34%</td></tr>
    <tr><td>Three single-task ViT-Base models</td><td>80.61%</td><td>0.907</td><td>95.38%</td></tr>
  </table>
  <p class="muted">Trained and tested on HAM10000 (split by lesion), APTOS 2019 and Kvasir-v2.</p>
</section>'''

ABOUT = '''
<section class="site-sec note-sec">
  <h2>Before you use this</h2>
  <p>This is a research prototype from an MS thesis. It has not been validated for clinical use, and its
  output must not guide diagnosis or treatment. The router only checks the type of image, not its quality,
  and results on images from other hospitals or cameras may be worse than the test results above.
  Uploaded images are processed in memory and are not saved.</p>
</section>'''

GR6 = int(gr.__version__.split('.')[0]) >= 6          # Gradio 6 takes theme/css in launch()
_style = dict(theme=theme, css=CSS)
with gr.Blocks(title='DualPath Mamba-ViT', **({} if GR6 else _style)) as demo:
    gr.HTML(HERO)
    gr.HTML('<h2 class="sec-title" id="analyze">Try it</h2>')
    with gr.Row(equal_height=False, elem_classes='analyzer'):
        with gr.Column(scale=5, elem_classes='panel'):
            inp = gr.Image(type='pil', label='Upload image', height=340,
                           sources=['upload', 'clipboard'])
            mode = gr.Radio(list(CHOICE_TO_TASK), value='Auto-detect', label='Image type')
            cam_on = gr.Checkbox(value=True, label='Show Grad-CAM++ heat map')
            with gr.Row():
                clear = gr.Button('Clear', variant='secondary')
                go = gr.Button('Analyze', variant='primary')
            ex = sorted(str(p) for p in (ROOT / 'examples').glob('*')
                        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            if ex:
                gr.Examples(ex, inputs=inp, label='Examples')
        with gr.Column(scale=7, elem_classes='panel'):
            res = gr.HTML(EMPTY_HTML)
            probs = gr.Label(num_top_classes=4, label='Class probabilities', visible=False,
                             show_heading=False, elem_classes='probs')
            cam_view = gr.ImageSlider(label='Grad-CAM++ (drag to compare with the input)',
                                      visible=False, height=380, interactive=False,
                                      elem_classes='slider')
    gr.HTML(BENEFITS)
    gr.HTML(HOW)
    gr.HTML(ABOUT)

    go.click(analyze, [inp, mode, cam_on], [res, probs, cam_view])
    inp.upload(lambda: (READY_HTML, gr.update(value=None, visible=False), gr.update(value=None, visible=False)), None, [res, probs, cam_view])
    clear.click(lambda: (None, EMPTY_HTML, gr.update(value=None, visible=False), gr.update(value=None, visible=False)), None,
                [inp, res, probs, cam_view])
    gr.HTML('<div class="foot">DualPath Mamba-ViT · research prototype · not a medical device</div>')

if __name__ == '__main__':
    demo.queue(max_size=16).launch(**(_style if GR6 else {}))
