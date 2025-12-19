# TextVision — End-to-End OCR System for Handwritten & Printed Text

TextVision is a full **end-to-end Optical Character Recognition (OCR) pipeline** designed to convert real-world document images (handwritten or printed) into clean, structured text.

It combines:
- Deep learning–based **text detection**
- Transformer-based **text recognition**
- Robust **layout & reading-order reconstruction**

---

## Project Motivation

Many educational, administrative, and historical documents still exist only on paper. Manual transcription is slow, expensive, and error-prone.

**TextVision** aims to:
- Automatically extract text from scanned notes
- Preserve reading order
- Produce clean text ready for downstream AI (LLMs, summarization, search, etc.)

---

## System Overview

```text
Input Image
   ↓
Text Detection (CRAFT)
   ↓
Word Cropping & Geometry
   ↓
Text Recognition (CRNN / PARSeq)
   ↓
Layout Reconstruction
   ↓
Final Text Output
```

<p align="center">
  <img alt="pipeline_overview" src="https://github.com/user-attachments/assets/cbf00997-0e7b-45ae-84ae-93e8700f2691" width="900"/>
</p>

---

## Project Structure

```text
TextVision/
├── data/               # datasets, crops, checkpoints
├── src/
│   ├── data/           # dataset construction & inspection
│   ├── detection/      # CRAFT-based text detection
│   ├── recognition/    # CRNN & PARSeq models
│   ├── layout/         # reading order & line grouping
│   └── pipeline/       # full OCR pipeline
├── notebooks/
└── README.md
```

> If your current `src/` folder is still flat, you can keep it as-is. The structure above is the recommended target once you refactor.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Text Detection (CRAFT)

We use **CRAFT (Character Region Awareness for Text)** to detect text regions.

**Why CRAFT**
- Handles irregular shapes (curved / rotated / dense text)
- Works well on handwritten strokes
- Produces high-quality word regions for recognition

<p align="center">
  <img alt="craft_detection" src="https://github.com/user-attachments/assets/137013b0-9e7e-4756-a91d-72bb005cf354" width="720"/>
</p>

Typical commands:

```bash
python -m src.detect_craft --image path/to/image.jpg
python -m src.crop_rois path/to/image.jpg data/crops
```

---

## Word Dataset Construction

Detected text regions are:
1. Cropped (word/line regions)
2. Perspective-warped (when applicable)
3. Saved as word images
4. Paired with ground-truth labels

### Example Flow (Input → Crops)

**1) Input image**
<p align="center">
  <img alt="dataset_input" src="https://github.com/user-attachments/assets/324b0fe1-3935-4b2c-80d1-eecca589e619" width="720"/>
</p>

**2) Cropped word regions**
<p align="center">
  <img alt="dataset_crops" src="https://github.com/user-attachments/assets/e91e22b9-1640-4804-bf33-4c931d548e0c" width="560"/>
</p>

**3) Polygon / geometry visualization**
<p align="center">
  <img alt="polygon_visualization" src="https://github.com/user-attachments/assets/7d43d91c-cbc7-46ec-a895-ba5599b4f5fa" width="720"/>
</p>

### Build the dataset

```bash
python -m src.build_word_dataset --split train --overwrite
```

Create train/val split:

```bash
python -m src.split_data
```

Inspect samples:

```bash
python -m src.inspect_dataset --split train --n 12 --out preview.png
```

---

## Text Recognition

### Models Supported

**1) CRNN + CTC (baseline / lightweight)**  
<p align="center">
  <img alt="crnn_arch" src="https://github.com/user-attachments/assets/9b391afe-a653-4412-a194-b6cdec55165c" width="720"/>
</p>

**2) PARSeq (Transformer-based / strong performance)**  
<p align="center">
  <img alt="parseq_arch" src="https://github.com/user-attachments/assets/2253df60-27b4-4d4f-934a-c4aedf242ad8" width="900"/>
</p>

---

### Train CRNN

```bash
python -m src.train --epochs 20 --batch_size 128 --lr 3e-4 --num_workers 4
```

### Evaluate samples (CRNN)

```bash
python -m src.eval_samples --ckpt data/checkpoints/crnn_epoch020.pth --max_batches 3
```

### PARSeq (recommended)

You can train/evaluate PARSeq using the external `parseq` repository and then run inference inside TextVision.

---

## Layout Reconstruction

Predicted words are grouped into lines based on:
- Y-coordinate proximity
- Left-to-right ordering

This restores the original reading flow of the document.

<p align="center">
  <img alt="layout_result" src="https://github.com/user-attachments/assets/f3cc87d3-f3fa-4dcc-91bc-739ebc5ec769" width="900"/>
</p>

---

## Full OCR Pipeline (Production)

One command from **image → text** (detector + recognizer + layout).

> If you want to use PARSeq, leave the CRNN checkpoint path empty (or pass an empty string) depending on your pipeline implementation.

```bash
python -m src.ocr_pipeline path/to/note.jpg data/crops path/to/recognizer_ckpt
```

Outputs (example):
- `data/crops/<image_stem>/ocr_lines.txt` (line-level)

<p align="center">
  <img alt="comparison_parseq" src="https://github.com/user-attachments/assets/fc8b31aa-f008-468e-bbff-10b65597ffa1" width="900"/>
</p>

---

## Integration with LLMs

The final line-level output is ready for:
- Summarization
- Question answering
- Note structuring
- RAG pipelines

Example flow:
1) OCR → `ocr_lines.txt`
2) Send text to an LLM with a prompt such as:
   - “Summarize these notes”
   - “Extract key topics”
   - “Generate flashcards”

---

## Results

| Model   | Exact Match Accuracy |
|--------|----------------------|
| CRNN   | ~0.81 (example)      |
| PARSeq | ~0.94 (example)      |

### Testing a real example

**Input**
<p align="center">
  <img alt="comparison_input" src="https://github.com/user-attachments/assets/a0893159-0e09-40c4-b397-314148ab3c18" width="900"/>
</p>

**CRNN output**
<p align="center">
  <img alt="comparison_crnn" src="https://github.com/user-attachments/assets/65e436f8-9fa6-4e92-85ed-1e6ce1c0e222" width="900"/>
</p>

**PARSeq output**
<p align="center">
  <img alt="comparison_parseq" src="https://github.com/user-attachments/assets/37a7b2ea-c3f9-4a02-a89d-8a08644740b9" width="900"/>
</p>

---

## Future Work

- Line-level confidence scoring
- Arabic handwriting support
- LLM-assisted error correction
- Applying the pipeline to medical reports

---

## Author

TextVision Project — Computer Engineering (OCR & Vision Systems)
