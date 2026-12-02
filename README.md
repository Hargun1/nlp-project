# 🔍 Photo Semantic Analyzer

**Upload a photo and get back a full semantic analysis of it: what it shows, where it is, what objects are in it, what every pixel belongs to, and what mood it has.**

It runs four pretrained **Vision Transformer** models together and combines their output into one readable report, in a simple web app on your own computer. You don't need an internet connection after the first run, an API key, or a GPU.

---

## Table of contents

1. [What it does](#-what-it-does)
2. [Example output](#-example-output)
3. [How it works](#-how-it-works)
4. [The models](#-the-models)
5. [Installation](#-installation)
6. [Running the app](#-running-the-app)
7. [Using the app](#-using-the-app)
8. [Sample photos](#-sample-photos)
9. [Customising](#-customising)
10. [Using it from Python code](#-using-it-from-python-code)
11. [Project structure](#-project-structure)
12. [Limitations](#-limitations)
13. [Troubleshooting](#-troubleshooting)
14. [Credits & licences](#-credits--licences)

---

## ✨ What it does

When you give it a photo, the app produces:

| # | Analysis | Question it answers | Model |
|---|---|---|---|
| 1 | **Captioning** | *"What is happening in this photo?"* A full English sentence. | BLIP |
| 2 | **Scene classification** | *"Where is this? Indoor, beach, office, street…?"* | CLIP |
| 3 | **Mood / vibe** | *"Does it feel happy, calm, busy, scary…?"* | CLIP |
| 4 | **Custom labels** | *"Is this more 'cat', 'dog' or 'car'?"* Any labels you type. | CLIP |
| 5 | **Object detection** | *"Which objects are in it, how many, and where?"* Coloured boxes with confidence. | YOLOS |
| 6 | **Main subject** | *"What is the photo mainly of, and where in the frame?"* | YOLOS + logic |
| 7 | **Semantic segmentation** | *"What does every single pixel belong to?"* Sky, road, wall, person… with % of the image. | SegFormer |

All of this is combined into a **Semantic report** at the top of the page.

---

## 📸 Example output

Input: `samples/cats_on_couch.jpg`

```
## Semantic report
Caption: Two cats sleeping on a couch

Scene: animal (29%), screenshot (19%), indoor (16%)
Mood / vibe: busy / crowded (27%), happy (18%)

Objects detected: 2× remote, 2× cat, 1× couch

What the image is made of (pixel area):
- bag: 25.9%
- person: 21.6%
- animal: 16.8%
- ...

Main subject: cat on the left, covering ~40% of the frame.

Your labels: cat (98%), car (1%), dog (1%)
```

Not every model gets every photo right. Here the caption and objects are correct, but the pixel labels ("bag", "person") are wrong. See [Limitations](#-limitations).

Besides the report you also get:

- the photo with **object boxes drawn on it**, plus a table of every object, its confidence and its pixel coordinates
- a **coloured segmentation overlay** and a plain class mask, plus a table of every region and its area
- **bar charts** of the scene, mood and custom-label scores

---

## 🧠 How it works

```
                        ┌──────────────────────────┐
                        │      Your photo          │
                        │ (resized to ≤1280 px)    │
                        └────────────┬─────────────┘
          ┌──────────────┬───────────┼──────────────┬──────────────────┐
          ▼              ▼           ▼              ▼                  ▼
   ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌──────────────┐
   │   BLIP     │ │   CLIP     │ │   CLIP     │ │   YOLOS    │ │  SegFormer   │
   │ captioning │ │  scene     │ │  mood +    │ │  object    │ │  semantic    │
   │            │ │  labels    │ │  custom    │ │  detection │ │ segmentation │
   └─────┬──────┘ └─────┬──────┘ └─────┬──────┘ └─────┬──────┘ └──────┬───────┘
         │              │              │              │               │
         ▼              ▼              ▼              ▼               ▼
     sentence      ranked tags    ranked tags   boxes + counts   pixel map + %
         └──────────────┴──────────────┴──────┬───────┴───────────────┘
                                              ▼
                               ┌─────────────────────────────┐
                               │   Semantic report (Markdown) │
                               │ + images, tables and charts  │
                               └─────────────────────────────┘
```

### What is a Vision Transformer?

A **Transformer** is the neural-network architecture behind models like GPT. A **Vision Transformer (ViT)** applies the same idea to images:

1. The image is cut into small square **patches** (for example 16×16 or 32×32 pixels).
2. Each patch is turned into a vector, a little like a "word" in a sentence.
3. **Self-attention** layers let every patch look at every other patch, so the model learns how parts of the image relate ("this fur belongs to the cat that is lying on the couch").
4. A task-specific **head** on top turns that understanding into a caption, a label, a box or a per-pixel map.

### How each model is used

- **BLIP** has a ViT image encoder and a text decoder. It writes the caption word by word, using beam search with 3 beams and at most 40 tokens.
- **CLIP** was trained on 400 million image–text pairs to put images and text into the same "meaning space". The app turns each label into a sentence ("a photo of a beach"), measures how close the photo is to each sentence, and applies softmax to get percentages. This is called **zero-shot classification**: CLIP was never trained on your labels, so you can type anything.
- **YOLOS** is a pure transformer object detector trained on COCO, which has 80 object types. Boxes below the confidence threshold are dropped. The **main subject** is the largest box that covers less than 80% of the frame, so a couch or bed filling the whole photo is ignored. Its position (left, center or right) and size are reported.
- **SegFormer** gives each pixel one of 150 ADE20K classes (wall, sky, floor, tree, road, person, car, …). The app upsamples the prediction to full resolution, colours each class, blends it over the photo and counts the share of pixels per class. Regions under 2% are left out of the report but still appear in the table.

---

## 🤖 The models

All models are downloaded automatically from [Hugging Face](https://huggingface.co) the first time you run the app, then cached on your computer.

| Task | Model ID | Architecture | Trained on | Download size |
|---|---|---|---|---|
| Captioning | `Salesforce/blip-image-captioning-base` | ViT-B + BERT decoder | COCO captions + web data | ~1 GB |
| Zero-shot classification | `openai/clip-vit-base-patch32` | ViT-B/32 + text transformer | 400M image–text pairs | ~600 MB |
| Object detection | `hustvl/yolos-small` | ViT (DeiT-S) | COCO (80 classes) | ~120 MB |
| Semantic segmentation | `nvidia/segformer-b2-finetuned-ade-512-512` | Mix Transformer (MiT-b2) | ADE20K (150 classes) | ~110 MB |

**Total disk space: about 2 GB.** On Windows without Developer Mode, Hugging Face may store some files twice, so it can use up to ~3.5 GB. The cache lives in `C:\Users\<you>\.cache\huggingface\hub`.

---

## 💻 Installation

### Requirements

- **Python 3.10 or newer** (tested on Python 3.13)
- About **5 GB of free disk space**: ~1 GB for PyTorch and libraries, ~2–3.5 GB for models
- **8 GB of RAM** recommended
- An internet connection for the first run only
- A GPU is **optional**. If you have an NVIDIA GPU with CUDA PyTorch installed, it is used automatically.

### Option A: one click (Windows)

Double-click **`run.bat`**. The first time, it will:

1. create a virtual environment in `.venv`
2. install CPU PyTorch and the other requirements
3. start the app

Every later run just starts the app.

### Option B: manual (Windows / macOS / Linux)

```bash
# 1. go to the project folder
cd trans

# 2. create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. install PyTorch (CPU build, smaller download)
pip install torch --index-url https://download.pytorch.org/whl/cpu
#    ...or with an NVIDIA GPU, pick the CUDA build at https://pytorch.org/get-started/locally/

# 4. install the rest
pip install -r requirements.txt
```

### Dependencies (`requirements.txt`)

| Package | Why |
|---|---|
| `torch` | Runs the neural networks |
| `transformers` | Loads the pretrained models from Hugging Face |
| `gradio` | Builds the web interface |
| `pillow` | Image loading and drawing boxes |
| `numpy` | Segmentation masks and colour blending |

---

## ▶️ Running the app

```bash
# Windows
.venv\Scripts\python app.py
# macOS / Linux
python app.py
```

You will see something like:

```
Running on cpu. First run downloads models (~2 GB).
* Running on local URL:  http://127.0.0.1:7860
```

Open **http://127.0.0.1:7860** in your browser. Stop the app with **Ctrl + C** in the terminal.

**Speed:** on a normal laptop CPU, a photo takes a few seconds to analyse. The very first analysis is slower because the models are loaded into memory then.

**Share with others:** change the last line of `app.py` to `demo.launch(share=True)` and Gradio gives you a temporary public link (valid 72 hours) that anyone can open. Only do this with photos you are happy for others to see.

---

## 🖱️ Using the app

```
┌──────────────────────────────┬──────────────────────────────────────────────┐
│  Your photo                  │  Semantic report                             │
│  [ upload | webcam | paste ] │  Caption, scene, mood, objects, regions…     │
│                              │                                              │
│  Detection threshold  ──●──  │  ┌ Scene & mood ┬ Objects ┬ Segmentation ┐   │
│  Overlay opacity      ──●──  │  │  bar charts / boxed image / overlay   │   │
│  Your labels [cat, dog, …]   │  │  + tables                             │   │
│  [ Analyze ]                 │  └───────────────────────────────────────┘   │
│  Sample photos ▢ ▢ ▢ ▢ ▢     │                                              │
└──────────────────────────────┴──────────────────────────────────────────────┘
```

1. **Add a photo** in one of three ways: **upload** a file, take one with your **webcam**, or **paste** from the clipboard. You can also click one of the **sample photos**.
2. Analysis starts **automatically** when you upload. Press **Analyze** to run it again after changing the settings.
3. Read the **Semantic report**, then open the tabs for details.

### Controls

| Control | Default | What it does |
|---|---|---|
| **Detection confidence threshold** | 0.70 | Only objects the detector is at least this sure about are shown. **Lower it** (e.g. 0.4) to find more objects, including more mistakes. **Raise it** (e.g. 0.9) to keep only very certain ones. |
| **Segmentation overlay opacity** | 0.50 | How strongly the segmentation colours cover the photo. 0.1 is nearly invisible, 0.9 is mostly colour. |
| **Your own labels** | empty | Type **at least two** comma-separated labels (e.g. `cat, dog, rabbit`). CLIP shows which one fits the photo best. Try things like `happy birthday, wedding, funeral` or `summer, winter`. |

### Tabs

| Tab | Contents |
|---|---|
| **Scene & mood** | Top 8 scene labels and top 5 moods as bar charts, plus your custom labels |
| **Objects** | The photo with coloured, labelled boxes, and a table of `object / confidence / box [x0, y0, x1, y1]` |
| **Semantic segmentation** | Colour overlay, plain class mask, and a table of every region with its share of the image |

---

## 🖼️ Sample photos

The [`samples/`](samples/) folder contains 10 tested photos from the public COCO dataset. They appear as clickable thumbnails in the app.

| Photo | Caption produced | Objects detected |
|---|---|---|
| `living_room.jpg` | A living room filled with furniture and a flat screen tv | 9 vases, 5 chairs, 3 potted plants, 2 TVs, 1 person, 1 clock |
| `bedroom.jpg` | A bedroom with a bed and a window | 49 books, bed, chair, 2 potted plants |
| `stop_sign_street.jpg` | A stop sign on the side of the road | stop sign, truck, bench |
| `skier.jpg` | A woman in a red jacket skiing down a hill | person, skis |
| `tennis_kids.jpg` | A group of kids standing on a tennis court | 13 people, 3 tennis rackets |
| `baseball.jpg` | A baseball player swinging at a ball during a game | 7 people, 2 baseball bats, 1 ball |
| `surfer.jpg` | A man in the water | person, surfboard |
| `tv_room.jpg` | A living room with a couch and a television | couch, chair, TV |
| `city_traffic.jpg` | The sky is clear *(weak caption)* | 10 cars, 5 people, 2 trucks |
| `cats_on_couch.jpg` | Two cats sleeping on a couch | 2 cats, 2 remotes, couch |

### What kind of your own photos work best?

✅ **Good:** street scenes, rooms (kitchen, bedroom, office), landscapes (beach, mountains, forest), sports, people doing things, animals, food on a table, vehicles.

❌ **Poor:** screenshots, documents and text, drawings, cartoons, memes, logos, X-rays, very dark or very blurry photos.

The object detector knows these **80 COCO classes**: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush.

Anything not in this list will not get a box. You can still find it with **Your own labels** (CLIP).

---

## 🛠️ Customising

Everything is in [`app.py`](app.py).

### Change the scene / mood labels

```python
SCENE_LABELS = [
    "indoor", "outdoor", "city street", "nature landscape", "beach", ...
]
MOOD_LABELS = [
    "happy", "calm", "sad", "energetic", ...
]
```

Add, remove or rename any labels. CLIP needs no retraining.

### Swap in bigger or different models

Change the model IDs near the top of `app.py`:

```python
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"   # try: Salesforce/blip-image-captioning-large
CLIP_MODEL    = "openai/clip-vit-base-patch32"            # try: openai/clip-vit-large-patch14
DETECT_MODEL  = "hustvl/yolos-small"                      # try: hustvl/yolos-base
SEG_MODEL     = "nvidia/segformer-b2-finetuned-ade-512-512"  # try: nvidia/segformer-b4-finetuned-ade-512-512
```

Bigger models are more accurate but slower and need more memory and disk space.

### Other tweaks

| What | Where in `app.py` |
|---|---|
| Max image size (default 1280 px) | `image.thumbnail((1280, 1280))` in `analyze()` |
| Caption length / quality | `max_new_tokens=40, num_beams=3` in `caption()` |
| Smallest region listed in the report (2%) | `if r[1] >= 0.02` in `analyze()` |
| "Main subject" ignores boxes over 80% of frame | `0.8 * W * H` in `analyze()` |
| Port / public link | `demo.launch(server_port=8000, share=True)` |

---

## 🐍 Using it from Python code

You can use the analyser without the web page, for example to process a whole folder:

```python
from pathlib import Path
from PIL import Image
import app

for path in Path("samples").glob("*.jpg"):
    (report, scenes, moods, boxed_img, objects,
     seg_overlay, seg_mask, regions, custom) = app.analyze(
        Image.open(path),
        0.7,              # detection threshold
        0.5,              # overlay opacity
        "cat, dog, car",  # custom labels ("" for none)
    )
    print(path.name)
    print(report)
    boxed_img.save(f"{path.stem}_objects.png")
    seg_overlay.save(f"{path.stem}_segments.png")
```

The individual functions are also available: `app.caption(img)`, `app.clip_scores(img, labels)`, `app.detect(img, threshold)` and `app.segment(img, opacity)`.

---

## 📁 Project structure

```
trans/
├── app.py             # the whole app: model loading, analysis and web UI
├── requirements.txt   # Python dependencies
├── run.bat            # one-click setup + launch for Windows
├── README.md          # this file
├── .gitignore         # keeps .venv and caches out of git
├── samples/           # 10 tested example photos
└── .venv/             # virtual environment (created on install, not in git)
```

### Inside `app.py`

| Section | Functions | Role |
|---|---|---|
| Model loading | `load_caption`, `load_clip`, `load_detector`, `load_segmenter` | Load each model once and cache it in memory (`lru_cache`) |
| Helpers | `color_for`, `get_font` | Stable distinct colour per class, font for box labels |
| Analysers | `caption`, `clip_scores`, `detect`, `segment` | One function per model |
| Pipeline | `analyze` | Runs everything and builds the report, tables and images |
| UI | `gr.Blocks(...)` | Gradio layout, controls, tabs and examples |

---

## ⚠️ Limitations

- **Pixel labelling is trained on scenes, not close-ups.** SegFormer learned from ADE20K (streets, rooms, landscapes). On close-ups of animals or objects it can give odd labels; on `cats_on_couch.jpg` it calls parts of the cats "bag" and "person". It works much better on wide scenes.
- **Captions can be vague or wrong.** For example, `city_traffic.jpg` gets "The sky is clear".
- **CLIP percentages are relative.** They show which label fits *best among the ones offered*, not an absolute certainty. If none of the labels fit, one still "wins". The "screenshot" score on the cats photo is an example.
- **Mood is a rough guess** based on visual style, not real emotion recognition.
- **Object detection is limited to the 80 COCO classes** listed above.
- **English only** for captions and labels.
- **The models can carry biases** from their training data. Don't use them for decisions about people.

---

## 🩺 Troubleshooting

| Problem | Fix |
|---|---|
| `To support symlinks on Windows…` warning | Harmless. Hugging Face just uses more disk space. To remove it, turn on **Developer Mode** in Windows Settings → System → For developers. |
| `Port 7860 is in use` / `Cannot find empty port` | The app is already running. Use the open tab, close the other terminal, or launch on another port: `demo.launch(server_port=7861)`. |
| `ModuleNotFoundError: No module named 'torch'` (or `gradio`, `transformers`) | The virtual environment isn't active. Run with `.venv\Scripts\python app.py`, or reinstall with the steps in [Installation](#-installation). |
| First run is stuck "downloading" | The models are ~2 GB, so give it time on slow internet. If it fails, run again; finished downloads are kept. |
| Very slow / runs out of memory | Close other apps, use smaller photos, or lower the max size in `image.thumbnail(...)`. A GPU speeds things up a lot. |
| No objects found | Lower the **detection threshold** slider, or check the object is in the 80 COCO classes. |
| `Please upload a photo first.` | You clicked Analyze with no image loaded. |
| `run.bat` closes instantly | Python isn't installed or isn't on PATH. Install it from [python.org](https://www.python.org/downloads/) and tick **"Add Python to PATH"**. |

---

## 📜 Credits & licences

- **BLIP**: Li et al., *"BLIP: Bootstrapping Language-Image Pre-training"*, Salesforce Research (BSD-3-Clause)
- **CLIP**: Radford et al., *"Learning Transferable Visual Models From Natural Language Supervision"*, OpenAI (MIT)
- **YOLOS**: Fang et al., *"You Only Look at One Sequence"*, HUST Vision Lab (Apache-2.0)
- **SegFormer**: Xie et al., *"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"*, NVIDIA (see NVIDIA's licence on the model card; research / non-commercial use)
- **Sample photos**: [COCO dataset](https://cocodataset.org), Flickr images under their original Creative Commons licences
- Built with [🤗 Transformers](https://github.com/huggingface/transformers), [PyTorch](https://pytorch.org) and [Gradio](https://gradio.app)

Check each model's licence on its Hugging Face page before any commercial use.
# nlp-project
