# Garbage Recognizer — Deep CNN Image Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nesteruh/garbage_recognizer_AMD/blob/main/src/garbage_classifier_colab.ipynb)

Project 4 - Algorithms for Massive Data, Master in Data Science for Economics,
Università degli Studi di Milano

A convolutional neural network that classifies images of waste into ten material
categories, trained on the [Garbage Classification v2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)
dataset (MIT license). The whole pipeline:  Kaggle download, preprocessing,
training, hyperparameter selection and evaluation and it runs end-to-end in a single
Google Colab notebook.

## Quick start (Google Colab)

1. Click the **Open in Colab** badge above.
2. In the second cell, set your Kaggle credentials (the two `"xxxxxx"`
   placeholders). A key can be created at *Kaggle → Account → Create New API
   Token*.
3. Run all cells (*Runtime → Run all*). A GPU runtime is recommended
   (*Runtime → Change runtime type → GPU*).

The dataset (~1 GB) is downloaded automatically through the Kaggle API; nothing
needs to be uploaded by hand.

## What the notebook does

| Step | Description |
|------|-------------|
| Download | Pulls Garbage v2 from Kaggle and auto-detects the image folder |
| Preprocessing | Resize to 128×128, normalise, train-only augmentation |
| Split | Stratified 70 / 10 / 20 train / validation / test |
| Models | Two CNNs implemented from scratch in PyTorch (SimplestCNN, DeepCNN) |
| Model selection | Grid search over learning rate and dropout on the validation set |
| Evaluation | Per-class precision/recall/F1, confusion matrix, ROC/AUC, error analysis |

## Results

The ten classes are *battery, biological, cardboard, clothes, glass, metal,
paper, plastic, shoes, trash* (12,259 images in the `standardized_384` view).

| Model | Test accuracy |
|-------|:-------------:|
| SimplestCNN (tuned) | 71.04% |
| **DeepCNN** | **74.80%** |

The selected DeepCNN reaches **74.8%** test accuracy and a macro-average
one-vs-rest **AUC of 0.963**.

## Report

The full report (dataset, methodology, scalability, experiments and discussion)
is in [`reports/report_garbage_latex.pdf`](reports/report_garbage_latex.pdf).

## Scalability

Images are streamed from disk in mini-batches via `ImageFolder` + `DataLoader`,
so memory use is independent of dataset size and the same code scales to the
full dataset and larger collections, benefiting directly from a GPU and extra
data-loading workers.