# tomato-leaves-classification
# Tomato Leaf Disease Classification

This project uses deep learning to classify images of tomato leaves as healthy or affected by a disease or pest. Early identification can help farmers treat problems sooner and reduce crop loss.

## Dataset

**Link:** [Tomato Leaf Dataset (Kaggle)](https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf)

The dataset has 10 classes of leaf images:

- Healthy
- Bacterial spot
- Early blight
- Late blight
- Leaf mold
- Septoria leaf spot
- Spider mites (two-spotted spider mite)
- Target spot
- Tomato mosaic virus
- Tomato yellow leaf curl virus

The dataset is not included in this repository. Download it from the link above.

## Folder structure

Arrange the images with one folder per class:

```
dataset/
├── train/
│   ├── <class_name>/
│   └── ...
└── val/
    ├── <class_name>/
    └── ...
```

## Workflow

1. Load and resize the images.
2. Augment the training images.
3. Train a classification model, such as a CNN.
4. Evaluate accuracy, precision, recall and F1-score on images not used for training.
