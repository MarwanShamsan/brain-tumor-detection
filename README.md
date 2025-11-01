---
title: Brain Tumor Detection 🧠
emoji: 🧩
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# 🧠 Brain Tumor Detection - MRI Classification

This Gradio app detects **brain tumors from MRI images** using traditional machine learning models.

### 🚀 Overview
- Preprocessing pipeline based on:
  - Anisotropic diffusion filtering
  - Skull stripping
  - Morphological operations
  - Watershed segmentation
  - MinMax feature scaling
- Classifier model: **Random forest** (trained locally)
- All preprocessing and model inference run directly in the browser via Hugging Face Spaces.

### ⚙️ Environment
To reproduce locally, install the same dependencies:

```bash
pip install -r requirements.txt