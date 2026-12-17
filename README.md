# Self-Evolving Industrial AI
### Intelligent Industrial Defect Detection Using Continual Deep Learning

## Project Overview

The **Self-Evolving Industrial AI System** is an intelligent visual inspection platform designed to identify known manufacturing defects, detect unusual patterns, and support the discovery of previously unseen defects.

The system uses deep learning and anomaly detection techniques to improve industrial quality inspection and support the learning of newly identified defect categories.

Unlike traditional inspection systems that focus only on predefined defect classes, this project explores a workflow for identifying unknown defects and incorporating newly verified defect examples into future model updates.

## Problem Statement

Traditional industrial inspection systems often depend on predefined defect categories and large amounts of labelled training data.

They may struggle when:
- A new type of defect appears.
- Only a few labelled examples are available.
- Defect patterns change over time.
- Previously learned defect knowledge is lost during model updates.

## Proposed Solution

This project proposes an AI-powered inspection system with the following workflow:

1. Upload a manufacturing product image or video.
2. Extract and preprocess images or video frames.
3. Identify known defect categories using a CNN-based model.
4. Use anomaly detection to flag unusual patterns.
5. Support new defect learning using a few labelled examples.
6. Explore replay-based learning to help retain previously learned knowledge.
7. Display inspection results through an interactive dashboard.

## Key Features

- **Known Defect Classification:** Identifies predefined defect categories.
- **Unknown Defect Flagging:** Uses anomaly detection to identify unusual samples for review.
- **Image Inspection:** Analyses uploaded manufacturing images.
- **Video Inspection:** Samples video frames for defect inspection.
- **Few-Shot Learning Experiment:** Explores learning new defect categories from limited examples.
- **Continual Learning Experiment:** Explores retaining previous defect knowledge during model updates.
- **Inspection History:** Maintains inspection results.
- **Reports:** Provides downloadable inspection results.

## System Architecture

```text
Manufacturing Image / Video
            |
            v
     Input Processing
            |
            v
     Image Preprocessing
            |
            v
    Deep Learning Model
       (MobileNetV2)
            |
            v
    Known Defect Detection
            |
            v
      Anomaly Detection
            |
       +----+----+
       |         |
       v         v
   Known       Unknown /
   Defect      Unusual
   Result      Pattern
       |         |
       +----+----+
            |
            v
   Engineer Verification
            |
            v
     New Defect Examples
            |
            v
   Incremental Learning
            |
            v
    Updated AI Model
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| CNN Architecture | MobileNetV2 |
| Anomaly Detection | Isolation Forest |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| User Interface | Streamlit |
| Development | Google Colab, VS Code |
| Version Control | Git, GitHub |

## Dataset

**Severstal Steel Defect Detection Dataset**

The project uses the Severstal Steel Defect Detection dataset, which contains steel manufacturing images and defect annotations.

The dataset supports four predefined defect classes.

## Model Information

- Input image size: 128 × 512 pixels
- Feature extraction: MobileNetV2
- Output layer: Four sigmoid outputs
- Classification: Multi-label defect prediction
- Anomaly detection: Isolation Forest

The classification model predicts image-level defect probabilities. It does not currently provide pixel-level defect segmentation.

## Project Structure

```text
Self-Evolving-Industrial-AI/
│
├── models/
│   ├── industrial_continual_learning_final.weights.h5
│   ├── industrial_anomaly_detector.pkl
│   ├── few_shot_model.pkl
│   └── replay_model.pkl
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/kuzhali-prabakar/Self-Evolving-Industrial-AI.git
```

### 2. Navigate to the Project

```bash
cd Self-Evolving-Industrial-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

## Future Enhancements

- Advanced unknown defect discovery.
- More robust few-shot learning.
- Improved continual learning with catastrophic forgetting evaluation.
- Real-time industrial camera integration.
- Defect localization and segmentation.
- Larger industrial datasets and additional manufacturing defect categories.

## Project Objective

To explore an intelligent and adaptive industrial visual inspection system that can classify known defects, flag unfamiliar patterns, and support the integration of newly identified defects through continual learning.

## Author

**Kuzhali Prabakar**

GitHub: https://github.com/kuzhali-prabakar

---

*Academic project focused on Deep Learning, Computer Vision, Anomaly Detection, and Continual Learning.*
