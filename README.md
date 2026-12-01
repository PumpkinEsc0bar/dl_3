---
title: Pneumonia Classification Customized CNN
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Human Disease Classification Using Customized CNN (Pneumonia Detection)

## Overview
A customized 3-block Convolutional Neural Network built from scratch in TensorFlow/Keras to classify chest X-ray images into **Normal** or **Pneumonia** using a balanced, patient-separated 200-image dataset.

## Architecture Highlights
- **Input:** `128 × 128 × 1` normalized grayscale chest X-rays
- **Training-Only Augmentation:** Random rotation (±5%), zoom (±10%), translation (±5%), and contrast adjustment
- **Feature Extractor:** 3 Conv2D blocks (`32 → 64 → 128` filters, `3×3` kernels) with Batch Normalization, ReLU, and `2×2` MaxPooling
- **Classifier Head:** Flatten → Dropout (`0.5`) → Dense (`128`, ReLU) → Dense (`1`, Sigmoid)

## Disclaimer
For academic and research demonstration only. Not a medical device or clinical diagnostic tool.
