# DeepFake Detection using Multi-Model Ensemble (PyTorch)

This repository presents a **DeepFake image detection system** built using **PyTorch** and **transfer learning**.  
The approach leverages an **ensemble of CNN and Transformer architectures** to improve robustness and generalization against sophisticated DeepFake manipulations.

---

## 📌 Project Overview

DeepFake detection is a challenging binary classification task due to:

- High visual realism of manipulated media  
- Compression and post-processing artifacts  
- Dataset bias and overfitting in single-model approaches  

To address these challenges, this project employs a **heterogeneous ensemble model** that combines multiple pretrained feature extractors and learns a unified decision boundary.

---

## 🧠 Model Architecture

The ensemble consists of the following pretrained backbones:

| Model | Type | Feature Dimension |
|------|------|------------------|
| Xception | CNN | 2048 |
| Vision Transformer (ViT) | Transformer | 768 |
| ResNet-18 | CNN | 512 |
| EfficientNet-B0 | CNN | 1280 |

All extracted feature vectors are concatenated into a single representation of size **4608**, followed by a dropout layer and a fully connected binary classifier.

---

## 🔄 Architecture Flow

```

Input Image (RGB)
│
├── Resize & Normalize (224 × 224)
│
▼
Parallel Feature Extraction
│
├── Xception (CNN) ────────────► 2048-d features
│
├── ResNet-18 (CNN) ───────────► 512-d features
│
├── EfficientNet-B0 (CNN) ─────► 1280-d features
│
└── Vision Transformer (ViT)
└── CLS Token ─────────► 768-d features
│
▼
Feature Concatenation
(2048 + 512 + 1280 + 768 = 4608)
│
▼
Regularization
└── Dropout
│
▼
Fully Connected Layer
│
▼
Binary Output Logit
(Real / Fake)

```

---

## 🚀 Key Features

- Multi-backbone ensemble learning  
- CNN and Transformer feature fusion  
- Transfer learning with pretrained models  
- Progressive fine-tuning strategy  
- GPU-optimized training pipeline  
- TorchMetrics-based evaluation  
- JSON-based inference output  

---

## 🗂 Dataset Structure

```

DATASET/
├── TRAIN_VAL/
│   ├── fake/
│   └── real/
└── TEST_DATA/
└── test/

````

- Images resized to **224 × 224**  
- Binary classification labels: `real`, `fake`  
- Train / validation split: **80% / 20%**

> ⚠️ The dataset is **not included** in this repository and should be stored locally.

---

## ⚙️ Installation

```bash
conda create -n torchenv python=3.10
conda activate torchenv

pip install torch torchvision timm transformers torchmetrics torchinfo tqdm matplotlib pillow
````

---

## 🧪 Training Strategy

### Phase 1: Feature Extraction

* All backbone models are frozen
* Only the final classifier layer is trained
* Learning rate: `1e-3`

### Phase 2: Fine-Tuning

* Last **50% of layers** of each backbone are unfrozen
* Learning rate reduced to `1e-5`
* Improves adaptation to DeepFake-specific features

---

## 📊 Evaluation Metrics

The following metrics are computed using **torchmetrics**:

* Accuracy
* Precision
* Recall
* AUROC
* AUC-PR

---

## 📈 Validation Performance

| Metric    | Score |
| --------- | ----- |
| Accuracy  | ~93%  |
| Precision | ~94%  |
| Recall    | ~96%  |
| AUROC     | ~0.98 |

The ensemble model consistently outperforms individual backbone architectures.

---

## 🔍 Inference and Prediction

Predictions on the test dataset are generated and saved as a JSON file.

### Example Output

```json
{
  "index1": { "prediction": "real" },
  "index2": { "prediction": "fake" }
}
```

Output file:

```bash
predictions.json
```

---

## 🧠 Why This Approach Works

* CNNs capture **local texture inconsistencies**
* Vision Transformers capture **global structural artifacts**
* Feature-level fusion improves robustness
* Progressive fine-tuning reduces overfitting

---

## 💻 Hardware & Framework

* PyTorch `2.9.0` with CUDA `13.0`
* GPU recommended (≥12 GB VRAM)
* Batch size: `32`

---

## 🔮 Future Improvements

* Video-based temporal modeling
* Knowledge distillation
* Model compression and pruning
* Explainability using Grad-CAM
* Cross-dataset generalization evaluation

---

## 👨‍💻 Author

**Harshit Gupta**
Deep Learning | Computer Vision | PyTorch

---

## 📜 License

This project is intended for **research and educational purposes only**.

```
