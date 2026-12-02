"""
Photo Semantic Analyzer
-----------------------
Upload a photo -> several Vision Transformer models analyse it:

  1. Caption               BLIP       (Salesforce/blip-image-captioning-base)
  2. Scene / concept tags  CLIP       (openai/clip-vit-base-patch32, zero-shot)
  3. Object detection      YOLOS      (hustvl/yolos-small)
  4. Semantic segmentation SegFormer  (nvidia/segformer-b2-finetuned-ade-512-512)

Run:  python app.py   ->  open http://127.0.0.1:7860
Models download automatically on first run (~2 GB total), then are cached.
"""

from __future__ import annotations

import colorsys
from pathlib import Path
from functools import lru_cache

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
    SegformerForSemanticSegmentation,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
CLIP_MODEL = "openai/clip-vit-base-patch32"
DETECT_MODEL = "hustvl/yolos-small"
SEG_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"

# Concepts CLIP scores the image against (edit freely).
SCENE_LABELS = [
    "indoor", "outdoor", "city street", "nature landscape", "beach", "mountains",
    "forest", "office", "kitchen", "bedroom", "restaurant", "sports event",
    "concert", "classroom", "selfie", "group photo", "portrait", "food",
    "animal", "vehicle", "building / architecture", "document or text",
    "screenshot", "artwork or painting", "night scene", "daytime scene",
]
MOOD_LABELS = [
    "happy", "calm", "sad", "energetic", "romantic", "scary", "mysterious",
    "busy / crowded", "lonely / empty", "professional",
]


# ---------------------------------------------------------------- model loading
@lru_cache(maxsize=None)
def load_caption():
    proc = BlipProcessor.from_pretrained(CAPTION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL).to(DEVICE).eval()
    return proc, model


@lru_cache(maxsize=None)
def load_clip():
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(DEVICE).eval()
    return proc, model


@lru_cache(maxsize=None)
def load_detector():
    proc = AutoImageProcessor.from_pretrained(DETECT_MODEL)
    model = AutoModelForObjectDetection.from_pretrained(DETECT_MODEL).to(DEVICE).eval()
    return proc, model


@lru_cache(maxsize=None)
def load_segmenter():
    proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL).to(DEVICE).eval()
    return proc, model


# -------------------------------------------------------------------- helpers
def color_for(i: int) -> tuple[int, int, int]:
    """Distinct, stable colour per class id."""
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def get_font(size: int = 16):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ------------------------------------------------------------------ analysers
@torch.inference_mode()
def caption(image: Image.Image) -> str:
    proc, model = load_caption()
    inputs = proc(images=image, return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    return proc.decode(out[0], skip_special_tokens=True).strip().capitalize()


@torch.inference_mode()
def clip_scores(image: Image.Image, labels: list[str]) -> dict[str, float]:
    proc, model = load_clip()
    prompts = [f"a photo of {l}" for l in labels]
    inputs = proc(text=prompts, images=image, return_tensors="pt", padding=True).to(DEVICE)
    probs = model(**inputs).logits_per_image.softmax(dim=-1)[0].cpu().tolist()
    return dict(sorted(zip(labels, probs), key=lambda kv: kv[1], reverse=True))


@torch.inference_mode()
def detect(image: Image.Image, threshold: float):
    proc, model = load_detector()
    inputs = proc(images=image, return_tensors="pt").to(DEVICE)
    outputs = model(**inputs)
    target = torch.tensor([image.size[::-1]], device=DEVICE)
    res = proc.post_process_object_detection(outputs, threshold=threshold, target_sizes=target)[0]

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = get_font(max(14, image.width // 60))
    detections = []
    for score, label_id, box in zip(res["scores"], res["labels"], res["boxes"]):
        lid = int(label_id)
        name = model.config.id2label[lid]
        x0, y0, x1, y1 = [float(v) for v in box]
        col = color_for(lid)
        draw.rectangle([x0, y0, x1, y1], outline=col, width=max(2, image.width // 300))
        text = f"{name} {score:.0%}"
        tb = draw.textbbox((x0, y0), text, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=col)
        draw.text((x0, y0), text, fill=(0, 0, 0), font=font)
        detections.append({"label": name, "score": float(score), "box": [round(v) for v in (x0, y0, x1, y1)]})
    detections.sort(key=lambda d: d["score"], reverse=True)
    return annotated, detections


@torch.inference_mode()
def segment(image: Image.Image, opacity: float):
    proc, model = load_segmenter()
    inputs = proc(images=image, return_tensors="pt").to(DEVICE)
    logits = model(**inputs).logits  # (1, C, h, w)
    logits = torch.nn.functional.interpolate(
        logits, size=image.size[::-1], mode="bilinear", align_corners=False
    )
    seg = logits.argmax(dim=1)[0].cpu().numpy()

    palette = np.array([color_for(i) for i in range(len(model.config.id2label))], dtype=np.uint8)
    color_mask = palette[seg]
    overlay = (np.asarray(image, dtype=np.float32) * (1 - opacity) + color_mask * opacity).astype(np.uint8)

    ids, counts = np.unique(seg, return_counts=True)
    total = seg.size
    regions = sorted(
        ((model.config.id2label[int(i)], c / total, int(i)) for i, c in zip(ids, counts)),
        key=lambda r: r[1], reverse=True,
    )
    return Image.fromarray(overlay), Image.fromarray(color_mask), regions


# ---------------------------------------------------------------- main pipeline
def analyze(image, det_threshold, seg_opacity, custom_labels):
    if image is None:
        raise gr.Error("Please upload a photo first.")
    image = image.convert("RGB")
    # keep things fast on CPU
    if max(image.size) > 1280:
        image.thumbnail((1280, 1280))

    cap = caption(image)
    scenes = clip_scores(image, SCENE_LABELS)
    moods = clip_scores(image, MOOD_LABELS)
    custom = {}
    extra = [l.strip() for l in (custom_labels or "").split(",") if l.strip()]
    if len(extra) >= 2:
        custom = clip_scores(image, extra)

    det_img, detections = detect(image, det_threshold)
    seg_overlay, seg_mask, regions = segment(image, seg_opacity)

    # ---- object counts
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1

    # ---- written report
    top_scene = list(scenes.items())[:3]
    top_mood = list(moods.items())[:2]
    main_regions = [r for r in regions if r[1] >= 0.02][:8]

    lines = [
        "## Semantic report",
        f"**Caption:** {cap}",
        "",
        "**Scene:** " + ", ".join(f"{k} ({v:.0%})" for k, v in top_scene),
        "**Mood / vibe:** " + ", ".join(f"{k} ({v:.0%})" for k, v in top_mood),
        "",
        "**Objects detected:** "
        + (", ".join(f"{n}× {k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) or "none above threshold"),
        "",
        "**What the image is made of (pixel area):**",
    ]
    lines += [f"- {name}: {frac:.1%}" for name, frac, _ in main_regions]

    # simple spatial / compositional reasoning
    if detections:
        W, H = image.size
        def box_area(d):
            return (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
        # ignore boxes that are basically the whole frame (e.g. a couch/bed you're sitting on)
        candidates = [d for d in detections if box_area(d) < 0.8 * W * H] or detections
        biggest = max(candidates, key=box_area)
        cx = (biggest["box"][0] + biggest["box"][2]) / 2 / W
        pos = "left" if cx < 0.33 else "right" if cx > 0.66 else "center"
        area = (biggest["box"][2] - biggest["box"][0]) * (biggest["box"][3] - biggest["box"][1]) / (W * H)
        lines += ["", f"**Main subject:** {biggest['label']} on the {pos}, covering ~{area:.0%} of the frame."]
    if custom:
        lines += ["", "**Your labels:** " + ", ".join(f"{k} ({v:.0%})" for k, v in list(custom.items())[:5])]

    report = "\n".join(lines)

    seg_table = [[name, f"{frac:.2%}"] for name, frac, _ in regions]
    det_table = [[d["label"], f"{d['score']:.0%}", str(d["box"])] for d in detections]

    return (
        report,
        scenes,
        moods,
        det_img,
        det_table,
        seg_overlay,
        seg_mask,
        seg_table,
        custom or None,
    )


# ------------------------------------------------------------------------- UI
with gr.Blocks(title="Photo Semantic Analyzer") as demo:
    gr.Markdown(
        "# 🔍 Photo Semantic Analyzer\n"
        "Upload a photo — Vision Transformers (BLIP, CLIP, YOLOS, SegFormer) caption it, "
        "classify the scene and mood, detect objects, and label every pixel."
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Your photo", sources=["upload", "webcam", "clipboard"])
            det_threshold = gr.Slider(0.3, 0.95, value=0.7, step=0.05, label="Detection confidence threshold")
            seg_opacity = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Segmentation overlay opacity")
            custom_labels = gr.Textbox(
                label="Optional: your own labels (comma-separated, CLIP zero-shot)",
                placeholder="e.g. cat, dog, car, birthday party",
            )
            btn = gr.Button("Analyze", variant="primary")
            gr.Examples(
                examples=sorted(str(p) for p in Path(__file__).with_name("samples").glob("*.jpg")),
                inputs=inp,
                label="Sample photos (click one, then Analyze)",
            )
        with gr.Column(scale=2):
            report = gr.Markdown()
            with gr.Tabs():
                with gr.Tab("Scene & mood"):
                    with gr.Row():
                        scenes = gr.Label(num_top_classes=8, label="Scene (CLIP)")
                        moods = gr.Label(num_top_classes=5, label="Mood (CLIP)")
                    custom_out = gr.Label(num_top_classes=10, label="Your labels")
                with gr.Tab("Objects"):
                    det_img = gr.Image(label="Detected objects (YOLOS)")
                    det_table = gr.Dataframe(headers=["object", "confidence", "box [x0,y0,x1,y1]"], wrap=True)
                with gr.Tab("Semantic segmentation"):
                    with gr.Row():
                        seg_overlay = gr.Image(label="Overlay (SegFormer)")
                        seg_mask = gr.Image(label="Class mask")
                    seg_table = gr.Dataframe(headers=["region", "area"], wrap=True)

    outputs = [report, scenes, moods, det_img, det_table, seg_overlay, seg_mask, seg_table, custom_out]
    btn.click(analyze, [inp, det_threshold, seg_opacity, custom_labels], outputs)
    inp.upload(analyze, [inp, det_threshold, seg_opacity, custom_labels], outputs)


if __name__ == "__main__":
    print(f"Running on {DEVICE}. First run downloads models (~2 GB).")
    demo.launch()
