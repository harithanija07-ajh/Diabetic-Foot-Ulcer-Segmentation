# Diabetic Foot Ulcer Segmentation Using Swin-UNet

## Summary
A Swin-UNet implemented from scratch in PyTorch for binary segmentation of diabetic foot ulcer regions. A hierarchical shifted-window transformer encoder-decoder with skip connections predicts a pixel-wise ulcer mask for each foot image.

## Architecture
<p align="center">
  <img src="swin_architecture.png" alt="Swin-UNet architecture" width="800">
</p>

- Patch embedding: 4 x 4 convolution, 32 channels
- Encoder: 3 stages of window and shifted-window attention, with patch merging
- Bottleneck: Swin block at 7 x 7 x 256
- Decoder: 3 stages of patch expansion, skip-connection concatenation and Swin blocks
- Output: final patch expansion and a 1 x 1 convolution

## Data Preparation
- Grayscale conversion, resize to 224 x 224, scaling to [0, 1]
- 70/15/15 train, validation and test split
- Training augmentation: affine transform, horizontal, vertical and combined flips

## Training
Adam optimizer, BCEWithLogitsLoss, batch size 32, up to 22 epochs, early stopping on validation loss.

## Repository Structure
```
├── swin_unet_segmentation.ipynb
├── swin_architecture.png
├── images/predictions.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Usage
Open the notebook in Google Colab (GPU runtime), set the dataset path, and run all cells.
The dataset is not distributed with this repository.

## Stack
Python, PyTorch, OpenCV, NumPy, scikit-learn, Matplotlib