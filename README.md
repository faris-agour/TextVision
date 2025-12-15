# 📘 Handwritten English OCR Project  

*A structured pipeline for exploring, validating, and preparing polygon-annotated handwritten English datasets.*

---

## 🔎 Project Overview

This project provides a **step-by-step OCR data pipeline** for handwritten English text datasets annotated at the **polygon (quadrilateral) level**.

The focus is on:
- Understanding polygon annotations  
- Validating dataset integrity  
- Preparing clean inputs for OCR model training and inference  

---

## 🧱 Project Structure

```notebooks/
└── 01_load_data_explore.ipynb

src/
├── controllers/
│   ├── __init__.py
│   ├── train.py
│   ├── infer.py
│   ├── predict_image.py
│   ├── recognize_parseq.py
│   └── eval_samples.py
│
├── helpers/
│   ├── __init__.py
│   ├── build_word_dataset.py
│   ├── config.py
│   ├── dataset.py
│   ├── download_data.py
│   ├── inspect_dataset.py
│   ├── split_data.py
│   └── utils.py
│
├── models/
│   ├── __init__.py
│   ├── model.py
│   └── charset.py
│
├── main.py
└── __init__.py

.env.example
requirements.txt
README.md
.gitignore
LICENSE

```

---

## 🧩 Pipeline Breakdown (Files, Steps, Outputs)

### 1️⃣ Dataset Download & Setup
**File:** `helpers/download_data.py`

**Output:**
```
data/
├── images/
└── annotations/
```

**Run:**
```bash
python -m helpers.download_data
```

---

### 2️⃣ Dataset Inspection & Validation
**File:** `helpers/inspect_dataset.py`

**Output:** Console validation report

**Run:**
```bash
python -m helpers.inspect_dataset
```

---

### 3️⃣ Dataset Parsing & Loading
**File:** `helpers/dataset.py`

**Output:** Parsed dataset objects (used internally)

---

### 4️⃣ Word-Level Dataset Construction
**File:** `helpers/build_word_dataset.py`

**Output:**
```
data/word_dataset/
├── images/
└── labels.txt
```

**Run:**
```bash
python -m helpers.build_word_dataset
```

---

### 5️⃣ Dataset Splitting
**File:** `helpers/split_data.py`

**Output:**
```
data/
├── train/
├── val/
└── test/
```

**Run:**
```bash
python -m helpers.split_data
```

---

### 6️⃣ Model Definition
**Files:** `models/model.py`, `models/charset.py`

**Output:** OCR model architecture

---

### 7️⃣ Model Training
**File:** `controllers/train.py`

**Output:**
```
checkpoints/
└── model.pth
```

**Run:**
```bash
python -m controllers.train
```

---

### 8️⃣ Inference & Prediction
**Files:** `controllers/infer.py`, `controllers/predict_image.py`, `controllers/recognize_parseq.py`

**Run Example:**
```bash
python -m controllers.predict_image --image path/to/image.jpg
```

---

### 9️⃣ Evaluation
**File:** `controllers/eval_samples.py`

**Run:**
```bash
python -m controllers.eval_samples
```

---

## ▶️ Recommended Run Order
```
1. download_data.py
2. inspect_dataset.py
3. build_word_dataset.py
4. split_data.py
5. train.py
6. infer.py / predict_image.py
7. eval_samples.py
```

---

## 📌 Project Status
🚧 Under active development
