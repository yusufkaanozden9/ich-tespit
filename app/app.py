"""Gradio demo: upload one head-CT series (DICOM files) and see
- which hemorrhage types the model detects in the scan (multi-label, tuned thresholds),
- per-slice probabilities with the decision thresholds,
- a Grad-CAM heatmap for any class on any slice.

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
BY_NAME = {v: k for k, v in NAMES.items()}
MODES = {"Balanced (best F1 per type)": "f1", "High sensitivity (screening)": "sens"}
COLORS = ["black", "tab:purple", "tab:red", "tab:blue", "tab:orange", "tab:green"]
DISCLAIMER = ("**Research demo — not a medical device.** Do not use for diagnosis or treatment decisions. "
              "Upload only de-identified images.")


def _optional(name: str) -> str | None:
    env = os.environ.get(f"ICH_{name.split('.')[0].upper()}")
    if env:
        return env
    try:
        return hf_hub_download(MODEL_REPO, name)
    except Exception:
        return None


def load_predictor() -> Predictor:
    s1 = os.environ.get("ICH_STAGE1") or hf_hub_download(MODEL_REPO, "best.pt")
    s2 = os.environ.get("ICH_STAGE2") or _optional("seq_best.pt")
    return Predictor(s1, s2, device="cpu", thresholds=_optional("thresholds.json"),
                     calibration=_optional("calibration.json"))


PRED: Predictor | None = None


def overlay(img_rgb: np.ndarray, cam: np.ndarray | None) -> np.ndarray:
    brain = np.repeat(img_rgb[..., :1], 3, axis=2)  # preprocess_series order: channel 0 = brain window
    if cam is None:
        return brain
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.6 * brain + 0.4 * heat).astype(np.uint8)


def prob_plot(p: np.ndarray, current: int, thr):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for j, lab in enumerate(LABELS):
        ax.plot(p[:, j], label=NAMES[lab], lw=2.5 if j == 0 else 1.4, color=COLORS[j])
        ax.axhline(thr[j], color=COLORS[j], ls=":", lw=0.8)
    ax.axvline(current, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1); ax.set_xlabel("slice (inferior → superior)"); ax.set_ylabel("probability")
    ax.set_title("dotted lines = per-type decision thresholds", fontsize=8)
    ax.legend(fontsize=7, ncol=3, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def scan_summary(p: np.ndarray, mode: str) -> str:
    d = PRED.decisions(p, mode)
    subtypes = [NAMES[l] for l in d["detected"] if l != "any"]
    note = "" if PRED.has_tuned_thresholds else " _(no tuned thresholds found: using 0.5)_"
    if not d["series"][0]:
        return f"### No hemorrhage detected at this operating point{note}"
    found = ", ".join(subtypes) if subtypes else "type unclear (only 'any' above threshold)"
    return f"### Hemorrhage detected: {found}{note}"


def slice_choices(p_slice: np.ndarray, mode: str) -> tuple[list[str], str]:
    """CAM class choices for one slice: detected types first, then the rest."""
    on = PRED.decisions(p_slice[None], mode)["slice"][0]
    detected = [NAMES[l] for j, l in enumerate(LABELS) if on[j] and j > 0]
    rest = [NAMES[l] for j, l in enumerate(LABELS) if NAMES[l] not in detected]
    default = detected[0] if detected else NAMES[LABELS[1 + int(p_slice[1:].argmax())]]
    return detected + rest, default


def analyze(files, mode_label):
    global PRED
    if not files:
        raise gr.Error("Upload the DICOM files of one head CT series.")
    PRED = PRED or load_predictor()
    mode = MODES[mode_label]
    paths = [f if isinstance(f, str) else f.name for f in files]
    hus, _ = load_dicom_series(paths)
    res = PRED.predict_series(hus)
    p = res["p_final"]
    top = int(p[:, 0].argmax())
    state = {"p": p, "images": res["images"], "inputs": res["inputs"], "mode": mode}
    choices, default = slice_choices(p[top], mode)
    img, slice_probs = show_slice(top, default, state)
    summary = {NAMES[l]: float(p[:, j].max()) for j, l in enumerate(LABELS)}
    return (scan_summary(p, mode), summary, prob_plot(p, top, PRED.thresholds["slice"][mode]),
            gr.update(maximum=len(p) - 1, value=top, visible=True),
            gr.update(choices=choices, value=default, visible=True), img, slice_probs, state)


def show_slice(i, cls_name, state):
    if not state:
        return None, None
    i = int(i)
    p = state["p"][i]
    cam = PRED.gradcam(state["inputs"][i], LABELS.index(BY_NAME[cls_name])) if cls_name else None
    return overlay(state["images"][i], cam), {NAMES[l]: float(p[j]) for j, l in enumerate(LABELS)}


def on_slider(i, state):
    if not state:
        return None, None, None, gr.update()
    choices, default = slice_choices(state["p"][int(i)], state["mode"])
    img, probs = show_slice(i, default, state)
    return (img, probs, prob_plot(state["p"], int(i), PRED.thresholds["slice"][state["mode"]]),
            gr.update(choices=choices, value=default))


def on_class(cls_name, i, state):
    return show_slice(i, cls_name, state)


with gr.Blocks(title="Intracranial Hemorrhage Detection") as demo:
    gr.Markdown("# Intracranial hemorrhage detection on head CT\n"
                "Upload **all DICOM files of one axial head-CT series**. A 2.5D EfficientNetV2 looks at each "
                "slice with its neighbours, a bidirectional GRU refines the predictions using the whole scan. "
                "Several hemorrhage types can be present at once; each has its own threshold, tuned on held-out "
                "data.\n\n" + DISCLAIMER)
    state = gr.State()
    with gr.Row():
        files = gr.File(file_count="multiple", label="DICOM files (.dcm)")
        with gr.Column():
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Operating point")
            btn = gr.Button("Analyze", variant="primary")
    verdict = gr.Markdown()
    summary = gr.Label(label="Highest probability in the scan, per type", num_top_classes=6)
    plot = gr.Plot(label="Per-slice probabilities")
    slider = gr.Slider(0, 1, step=1, label="Slice", visible=False)
    cls = gr.Dropdown(label="Grad-CAM for type (detected types listed first)", visible=False)
    with gr.Row():
        img = gr.Image(label="Brain window + Grad-CAM", height=384)
        slice_probs = gr.Label(label="This slice", num_top_classes=6)
    btn.click(analyze, [files, mode], [verdict, summary, plot, slider, cls, img, slice_probs, state])
    slider.release(on_slider, [slider, state], [img, slice_probs, plot, cls])
    cls.input(on_class, [cls, slider, state], [img, slice_probs])

if __name__ == "__main__":
    # ICH_SHARE=1: public gradio.live link (e.g. when run from a Colab notebook)
    demo.launch(share=os.environ.get("ICH_SHARE") == "1")
