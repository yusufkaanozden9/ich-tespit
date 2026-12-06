"""Gradio demo: upload one head-CT series (DICOM files), see per-slice hemorrhage
probabilities, and a Grad-CAM heatmap of where the model looked.

Research / education demo. NOT a medical device.
"""
from __future__ import annotations

import os

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download

from ich.config import LABELS
from ich.inference import Predictor, load_dicom_series

MODEL_REPO = os.environ.get("ICH_MODEL_REPO", "")
NAMES = {"any": "Any hemorrhage", "epidural": "Epidural", "intraparenchymal": "Intraparenchymal",
         "intraventricular": "Intraventricular", "subarachnoid": "Subarachnoid", "subdural": "Subdural"}
DISCLAIMER = ("**Research demo — not a medical device.** Do not use for diagnosis or treatment decisions. "
              "Upload only de-identified images.")


def load_predictor() -> Predictor:
    s1 = os.environ.get("ICH_STAGE1") or hf_hub_download(MODEL_REPO, "best.pt")
    try:
        s2 = os.environ.get("ICH_STAGE2") or hf_hub_download(MODEL_REPO, "seq_best.pt")
    except Exception:
        s2 = None
    return Predictor(s1, s2, device="cpu")


PRED: Predictor | None = None


def overlay(img_rgb: np.ndarray, cam: np.ndarray | None) -> np.ndarray:
    brain = np.repeat(img_rgb[..., :1], 3, axis=2)  # brain window, grey
    if cam is None:
        return brain
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.6 * brain + 0.4 * heat).astype(np.uint8)


def prob_plot(p: np.ndarray, current: int):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for j, lab in enumerate(LABELS):
        ax.plot(p[:, j], label=NAMES[lab], lw=2.5 if j == 0 else 1.4, color="black" if j == 0 else None)
    ax.axvline(current, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1); ax.set_xlabel("slice (inferior → superior)"); ax.set_ylabel("probability")
    ax.legend(fontsize=7, ncol=3, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def analyze(files):
    global PRED
    if not files:
        raise gr.Error("Upload the DICOM files of one head CT series.")
    PRED = PRED or load_predictor()
    paths = [f if isinstance(f, str) else f.name for f in files]
    hus, _ = load_dicom_series(paths)
    res = PRED.predict_series(hus)
    p = res["p_final"]
    top = int(p[:, 0].argmax())
    summary = {NAMES[l]: float(p[:, j].max()) for j, l in enumerate(LABELS)}
    state = {"p": p, "images": res["images"], "inputs": res["inputs"]}
    img, slice_probs = show_slice(top, state)
    return (summary, prob_plot(p, top), gr.update(maximum=len(p) - 1, value=top, visible=True),
            img, slice_probs, state)


def show_slice(i, state):
    if not state:
        return None, None
    i = int(i)
    p = state["p"][i]
    cls = 1 + int(p[1:].argmax())  # most likely subtype
    cam = PRED.gradcam(state["inputs"][i], cls) if p[0] > 0.2 else None
    return overlay(state["images"][i], cam), {NAMES[l]: float(p[j]) for j, l in enumerate(LABELS)}


def on_slider(i, state):
    img, probs = show_slice(i, state)
    return img, probs, prob_plot(state["p"], int(i)) if state else None


with gr.Blocks(title="Intracranial Hemorrhage Detection") as demo:
    gr.Markdown("# Intracranial hemorrhage detection on head CT\n"
                "Upload **all DICOM files of one axial head-CT series**. A 2.5D EfficientNetV2 looks at each "
                "slice with its neighbours, a bidirectional GRU refines the predictions using the whole scan.\n\n"
                + DISCLAIMER)
    state = gr.State()
    with gr.Row():
        files = gr.File(file_count="multiple", label="DICOM files (.dcm)")
        summary = gr.Label(label="Highest probability in the scan", num_top_classes=6)
    btn = gr.Button("Analyze", variant="primary")
    plot = gr.Plot(label="Per-slice probabilities")
    slider = gr.Slider(0, 1, step=1, label="Slice", visible=False)
    with gr.Row():
        img = gr.Image(label="Brain window + Grad-CAM (shown when P(any) > 0.2)", height=384)
        slice_probs = gr.Label(label="This slice", num_top_classes=6)
    btn.click(analyze, files, [summary, plot, slider, img, slice_probs, state])
    slider.release(on_slider, [slider, state], [img, slice_probs, plot])

if __name__ == "__main__":
    demo.launch()
