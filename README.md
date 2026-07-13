# MagFace

Train and compare face embeddings whose vector magnitude encodes recognition
quality, following [Meng et al., 2021](https://arxiv.org/abs/2103.06627). A
low-quality face (blurry, extreme pose, occluded) naturally gets a
lower-magnitude embedding, so quality falls out of training instead of
needing a separate model.

## Project layout

```
magface/
    align.py      # MTCNN detection + 112x112 ArcFace-template alignment
    backbone.py   # IResNet backbone family (iresnet18/34/50/100)
    losses.py     # MagLoss: magnitude-aware angular margin
    dataset.py    # identity-folder dataset loading
    train.py      # training loop, writes checkpoints/{last,best}.pt
    compare.py    # load a checkpoint, compare two face images
    app.py        # local Gradio UI for face comparison
    utils.py      # seeding, device selection, checkpoint I/O
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Expects a dataset laid out as one folder per identity:

```
data_dir/
    person_a/*.jpg
    person_b/*.jpg
    ...
```

If your images aren't already aligned 112x112 crops, align them first:

```bash
python -m magface.align --input_dir RAW_DIR --output_dir ALIGNED_DIR
```

This repo was developed against the
[Celebrity Faces Dataset](https://www.kaggle.com/datasets/bhaveshmittal/celebrity-face-recognition-dataset)
(not included here — download it separately and place it alongside this
project, or point `--data_dir` at your own dataset).

## Train

```bash
python -m magface.train --data_dir "Celebrity Faces Dataset" --epochs 40
```

Writes `checkpoints/last.pt` and `checkpoints/best.pt` (each carries the
config needed to rebuild the model in `compare.py`). Checkpoints are not
committed to this repo — train your own or provide a download link.

## Compare two faces

```bash
python -m magface.compare --checkpoint checkpoints/best.pt \
    --img1 a.jpg --img2 b.jpg --align --threshold 0.28
```

Or as a library:

```python
from magface.compare import FaceComparator

comparator = FaceComparator("checkpoints/best.pt", align=True)
result = comparator.compare("a.jpg", "b.jpg")
# {"cosine_similarity": 0.41, "quality1": 0.62, "quality2": 0.58, "match": True, ...}
```

## Web UI

```bash
python -m magface.app --checkpoint checkpoints/best.pt
```

Opens a local Gradio demo at `http://127.0.0.1:7860` for uploading two
photos and checking whether they show the same person. Pass `--share` only
if you explicitly want a public Gradio-hosted link (off by default).
