# Brain-Tumor-Segmentation

Brain Tumor Segmentation using U-NET - A deep learning model for automatic segmentation of brain tumors from medical imaging data.

## Overview

This project implements a U-NET architecture for semantic segmentation of brain tumors in medical images. The model is trained using TensorFlow/Keras and employs advanced techniques like data augmentation, mixed loss functions, and learning rate scheduling to achieve robust segmentation performance.

## Features

- **U-NET Architecture**: Encoder-decoder based convolutional neural network with skip connections
- **Data Augmentation**: Random flips and transformations to improve generalization
- **Mixed Loss Function**: Combines Binary Cross-Entropy and Dice Loss for better performance
- **Learning Rate Scheduling**: Dynamic learning rate reduction on validation plateau
- **Early Stopping**: Prevents overfitting by monitoring validation Dice coefficient
- **Model Checkpointing**: Saves the best model based on validation metrics

