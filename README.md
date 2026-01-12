# Spatio-Temporal Decomposed Network for Radar HAR

This repository contains the official PyTorch implementation of the **Spatio-Temporal Decomposed Network** for Micro-Doppler based Human Activity Recognition (HAR).

<!-- Insert Overall Scheme Figure -->
<p align="center">
  <img src="assets/Whole.png" alt="Overall Scheme" width="800">
  <br>
  <em>Figure 1:  A multi-target action recognition method based on UWB MIMO radar Space-Time-Frequency fusion features.</em>
</p>

<!-- Insert Network Architecture Figure -->
<p align="center">
  <img src="assets/STD-Net.png" alt="Network Architecture" width="500">
  <br>
  <em>Figure 2:   The structure diagram of STD-Net..</em>
</p>

## 🚀 Features
- **Decomposed Architecture**: Splits convolutions into frequency and temporal domains for parameter efficiency.
- **Dual-Stream Input**: Utilizes both Amplitude and Phase information from Micro-Doppler signatures.
- **Robust Training**: Implements Focal Loss to handle class imbalance.

## 📂 Data Preparation
The dataset structure should be organized as follows:

```text
data/
├── train/
│   ├── A1/ (Action 1)
│   │   └── H1_S1_A1_P1_1_f1.mat
│   └── ...
└── test/
    └── ...
