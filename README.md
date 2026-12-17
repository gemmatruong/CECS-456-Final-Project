# CECS 456 Project 3 – Tomato Leaf Disease Classification (PlantVillage)

Compares a small CNN trained from scratch (SmallCNN) with an ImageNet-pretrained ResNet18, fine-tuned on the
10 tomato classes of PlantVillage. All settings are in `configs/default.yaml` (seed 42).

| Model | Test accuracy | Test macro-F1 | Training time (i7-1365U CPU) |
|---|---:|---:|---:|
| SmallCNN | 0.9681 | 0.9593 | 45 min |
| ResNet18 | 0.9956 | 0.9930 | 88 min |

## 1. Install

Python 3.13, Windows PowerShell, CPU only:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## 2. Data

1. Download the dataset from Kaggle: <https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset>.
   Save it as `archive.zip` in this folder.
2. Extract the 10 tomato classes and build the train/val/test split:

```powershell
.\.venv\Scripts\python.exe -m src.extract_data
.\.venv\Scripts\python.exe -m src.prepare_data
```

The split used for the reported results is saved in `splits/manifest.csv` (seed 42), and training reads it from there.

## 3. Train

```powershell
.\.venv\Scripts\python.exe -m src.train --model small_cnn
.\.venv\Scripts\python.exe -m src.train --model resnet18
```

## 4. Evaluate

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --model small_cnn
.\.venv\Scripts\python.exe -m src.evaluate --model resnet18
.\.venv\Scripts\python.exe -m src.figures
```

Results go to `outputs/`. The reported results are already in `outputs/results_summary.md` and `outputs/<model>/`.
Seeds are fixed, but results on different hardware may differ by a few test images.

## Sources

- A. Ali, "PlantVillage Dataset," Kaggle. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset (accessed Dec. 6, 2026).
- TorchVision maintainers and contributors, "TorchVision: PyTorch's Computer Vision library," ResNet18_Weights.IMAGENET1K_V1. https://pytorch.org/vision/
- W. Zhang, "Convolutional Neural Network (I-II-III)," CECS 456 Machine Learning lecture slides, California State University, Long Beach, Fall 2026.
- This project was completed with Claude AI assistance. 
