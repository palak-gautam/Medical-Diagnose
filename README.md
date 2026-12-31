# Medical Diagnose

### Image-Based Medical Classification — Experimental Demonstration

Medical Diagnose is an experimental image-classification application that evaluates medical images using three independent deep-learning models:

- Respiratory X-ray classification
- Brain MRI classification
- Skin-lesion classification

Users select a task and upload an image. The corresponding model returns its highest-scoring predicted classes and associated model scores.

**This is a research and educational prototype, not a clinically validated diagnostic system or medical device.**

---

## Project Overview

| Component | Implementation |
|---|---|
| Application | Flask |
| Deep-learning framework | PyTorch |
| Image backbone | MobileNetV3-Small |
| Feature dimension | 576 |
| Classification head | 576 → 128 → 64 → classes |
| Image input | RGB, 224 × 224 |
| Image preprocessing | Resize, center crop, normalization |
| Supported tasks | Respiratory, Brain MRI, Skin |
| Model bundles | Three independent task-specific bundles |

Each task has its own trained model and class mapping. The application does not combine these tasks into one classifier.

## 1. System Architecture

### Inference workflow

```text
                 User
                  |
                  v
          Select classification task
                  |
                  v
             Upload image
                  |
                  v
          Image validation
                  |
                  v
       RGB image preprocessing
                  |
                  v
       Resize to 256 × 256
                  |
                  v
        Center crop 224 × 224
                  |
                  v
        ImageNet normalization
                  |
                  v
       Select task-specific model
           /       |       \
          /        |        \
         v         v         v
    Respiratory   Brain     Skin
      model        model    model
         \         |        /
          \        |       /
           v       v      v
          Feature extraction
                  |
                  v
          Classification head
                  |
                  v
           Softmax model scores
                  |
                  v
          Top predictions
                  |
                  v
          Results interface
```

### Model architecture

Each model uses a MobileNetV3-Small feature extractor and a task-specific multilayer perceptron classifier.

| Layer | Configuration |
|---|---|
| Feature extractor | MobileNetV3-Small |
| Feature output | 576 dimensions |
| Hidden layer 1 | 128 neurons + ReLU |
| Dropout 1 | 0.30 |
| Hidden layer 2 | 64 neurons + ReLU |
| Dropout 2 | 0.20 |
| Output layer | Number of classes for the selected task |
| Output | Softmax scores |

The feature extractor uses ImageNet-pretrained weights and is frozen in the described model configuration. The task-specific classification head produces the class scores.

### Image preprocessing

All three task pipelines use the same inference preprocessing:

1. Convert the image to RGB.
2. Resize to 256 pixels.
3. Apply a 224 × 224 center crop.
4. Convert the image to a tensor.
5. Normalize using ImageNet channel statistics.

Mean: `[0.485, 0.456, 0.406]`

Standard deviation: `[0.229, 0.224, 0.225]`

---

## 2. Classification Tasks and Datasets

The project currently covers three independently trained classification tasks.

### A. Respiratory X-ray

**Dataset source:** [COVID-19 Radiography Database — Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

Classes:

- COVID
- Lung_Opacity
- Normal
- Viral Pneumonia

Prepared image manifest: 21,165 records.

### B. Brain MRI

**Dataset source:** [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Classes:

- glioma
- meningioma
- notumor
- pituitary

Prepared image manifest: 7,200 records.

### C. Skin Lesions

**Dataset source:** [Skin Cancer MNIST: HAM10000 — Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

Classes:

- akiec
- bcc
- bkl
- df
- mel
- nv
- vasc

Prepared image manifest: 10,015 records.

### Dataset preparation summary

| Dataset | Prepared image records | Held-out test records |
|---|---:|---:|
| Respiratory | 21,165 | 3,167 |
| Brain MRI | 7,200 | 1,584 |
| Skin lesions | 10,015 | 2,008 |
| **Total** | **38,380** | **6,759** |

The prepared image counts describe the project manifest; the test counts describe the held-out evaluation subset. They are not interchangeable.

The project includes image auditing, duplicate checks and dataset manifests. Dataset source labels are retained for supervised classification.

---

## 3. Results and Evaluation

**Evaluation date:** 31 December 2026

All 6,759 records in the selected held-out test manifest were evaluated successfully.

| Task | Test images | Accuracy | Balanced accuracy | Macro F1 | Top-3 accuracy |
|---|---:|---:|---:|---:|---:|
| Respiratory | 3,167 | 90.81% | 91.46% | 91.79% | 100.00% |
| Brain MRI | 1,584 | 92.11% | 91.96% | 91.83% | 98.11% |
| Skin | 2,008 | 68.92% | 62.17% | 54.67% | 93.87% |

### Evaluation coverage

| Evaluation item | Result |
|---|---:|
| Expected test images | 6,759 |
| Successfully evaluated | 6,759 |
| Overall test-manifest coverage | 100% |
| Classification tasks | 3 |

Coverage means that every record in the selected test manifest was processed. It does not mean that every possible medical condition or real-world image is supported.

### Complete evaluation report

- [Complete human-readable evaluation report](results/complete_evaluation/evaluation_report.md)
- [Complete evaluation package documentation](results/complete_evaluation/README.md)
- [Project summary — JSON](results/complete_evaluation/project_summary.json)
- [Project summary — CSV](results/complete_evaluation/project_summary.csv)
- [Evaluation metadata and reproducibility information](results/complete_evaluation/evaluation_metadata.json)

### Respiratory model report

- [Task metrics](results/complete_evaluation/respiratory/metrics.json)
- [Classification report](results/complete_evaluation/respiratory/classification_report.json)
- [Per-class precision, recall and F1](results/complete_evaluation/respiratory/per_class_metrics.csv)
- [Confusion matrix — PNG](results/complete_evaluation/respiratory/confusion_matrix.png)
- [Confusion matrix — CSV](results/complete_evaluation/respiratory/confusion_matrix.csv)
- [ROC curves](results/complete_evaluation/respiratory/roc_curves.png)
- [Precision-recall curves](results/complete_evaluation/respiratory/precision_recall_curves.png)
- [Reliability diagram](results/complete_evaluation/respiratory/reliability_diagram.png)

### Brain MRI model report

- [Task metrics](results/complete_evaluation/brain/metrics.json)
- [Classification report](results/complete_evaluation/brain/classification_report.json)
- [Per-class precision, recall and F1](results/complete_evaluation/brain/per_class_metrics.csv)
- [Confusion matrix — PNG](results/complete_evaluation/brain/confusion_matrix.png)
- [Confusion matrix — CSV](results/complete_evaluation/brain/confusion_matrix.csv)
- [ROC curves](results/complete_evaluation/brain/roc_curves.png)
- [Precision-recall curves](results/complete_evaluation/brain/precision_recall_curves.png)
- [Reliability diagram](results/complete_evaluation/brain/reliability_diagram.png)

### Skin-lesion model report

- [Task metrics](results/complete_evaluation/skin/metrics.json)
- [Classification report](results/complete_evaluation/skin/classification_report.json)
- [Per-class precision, recall and F1](results/complete_evaluation/skin/per_class_metrics.csv)
- [Confusion matrix — PNG](results/complete_evaluation/skin/confusion_matrix.png)
- [Confusion matrix — CSV](results/complete_evaluation/skin/confusion_matrix.csv)
- [ROC curves](results/complete_evaluation/skin/roc_curves.png)
- [Precision-recall curves](results/complete_evaluation/skin/precision_recall_curves.png)
- [Reliability diagram](results/complete_evaluation/skin/reliability_diagram.png)

### Individual test predictions

The evaluation package also preserves the individual test outputs:

- [All task predictions](results/complete_evaluation/predictions/all_datasets_predictions_full.csv)
- [Respiratory predictions](results/complete_evaluation/predictions/respiratory_predictions_full.csv)
- [Brain MRI predictions](results/complete_evaluation/predictions/brain_predictions_full.csv)
- [Skin predictions](results/complete_evaluation/predictions/skin_predictions_full.csv)

These records include the true label, predicted label, top-ranked classes and their model scores.

### Interpreting the results

Respiratory and brain MRI achieved higher aggregate test performance than the skin-lesion classifier.

The skin task has substantial class imbalance, and its macro F1 is notably lower than its weighted F1. Performance therefore varies considerably between lesion categories.

The brain MRI classifier also has lower recall for glioma than for the other brain classes. These class-level differences are documented in the detailed reports.

The project-level averages are descriptive summaries across three different classification tasks. They do not represent the performance of a single combined classifier.

---

## 4. Repository Structure

```text
Medical-Diagnose/
│
├── README.md
├── requirements.txt
│
├── artifacts/
│   └── models/
│       ├── respiratory_model_bundle.pt
│       ├── brain_model_bundle.pt
│       └── skin_model_bundle.pt
│
├── data/
│   └── splits/
│       └── test_manifest.csv
│
├── notebooks/
│
├── results/
│   └── complete_evaluation/
│       ├── README.md
│       ├── evaluation_report.md
│       ├── evaluation_metadata.json
│       ├── project_summary.json
│       ├── project_summary.csv
│       ├── respiratory/
│       ├── brain/
│       ├── skin/
│       └── predictions/
│
└── webapp/
    ├── app.py
    ├── templates/
    └── static/
        ├── css/
        └── js/
```

---

## 5. Setup and Execution

### Requirements

- Python 3.10 or compatible environment
- PyTorch
- torchvision
- Flask
- NumPy
- Pandas
- Pillow
- scikit-learn

Install project dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch or torchvision is not installed in the environment, install compatible versions for the available CPU or CUDA configuration.

### Dataset setup

The original datasets are hosted independently on Kaggle. Download the three datasets from their respective source pages and make them available to the dataset preparation and evaluation workflow.

The prepared manifest records image identifiers, labels, dataset information and paths. Ensure that the source image directories are available and that the manifest paths resolve before running evaluation.

### Run the web application

From the repository root:

```bash
python webapp/app.py
```

Open the local Flask address printed by the application.

The application provides separate image-upload workflows for respiratory X-ray, brain MRI and skin-lesion classification.

Model bundle files must be present in `artifacts/models/` for inference.

---

## 6. Limitations and Responsible Use

Medical Diagnose is an experimental research and educational prototype.

- It is not clinically validated and is not a medical device.
- It must not be used for diagnosis, treatment selection, triage or other real-world medical decisions.
- Test performance on public datasets does not establish clinical safety or generalization to hospitals, scanners, populations or image acquisition conditions not represented in those datasets.
- Dataset imbalance and label quality affect the reported metrics.
- Skin-lesion classification has weaker macro-level performance than the other two tasks.
- Glioma recall is lower than the recall of the other brain MRI classes.
- Softmax outputs are uncalibrated model scores. They must not be interpreted as calibrated probabilities or clinical confidence.
- The three task-specific models have separate label spaces and cannot be treated as one unified disease classifier.
- Independent external validation, clinical review, broader datasets and further model evaluation would be necessary before any clinical application could be considered.

Predictions should never replace assessment by a qualified healthcare professional.

---

## 7. Technology Stack

| Area | Technology |
|---|---|
| Deep learning | PyTorch |
| Image models | MobileNetV3-Small |
| Computer vision | torchvision, Pillow |
| Data processing | NumPy, Pandas |
| Evaluation | scikit-learn |
| Visualisation | Matplotlib |
| Web application | Flask |
| Development | Python, Jupyter / Google Colab |
| Version control | Git and GitHub |

---

## 8. Project Status

The current implementation includes:

- Three task-specific image-classification models.
- Flask-based image inference workflows.
- A redesigned web interface.
- Held-out test evaluation across 6,759 images.
- Per-task classification reports and diagnostic plots.
- Saved individual predictions and project-level evaluation artifacts.

Further work includes end-to-end application testing, reproducibility checks, model and dataset auditing, and final presentation improvements.

---

## Medical Disclaimer

Medical Diagnose is provided strictly for research, educational and demonstration purposes. It is not intended to diagnose, prevent, monitor or treat any disease. Do not use its outputs to make medical decisions. Consult qualified healthcare professionals for medical concerns.
