# Medical Diagnose — Dataset Documentation

This directory documents the datasets used in the Medical Diagnose experimental AI project.

## 1. Respiratory X-ray Dataset

**Dataset:** COVID-19 Radiography Database

**Classes:**
- COVID
- Lung Opacity
- Normal
- Viral Pneumonia

**Original image count:** 42,330

**Source:** https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

## 2. Brain MRI Dataset

**Dataset:** Brain Tumor MRI Dataset

**Classes:**
- Glioma
- Meningioma
- No Tumor
- Pituitary

**Original image count:** 7,200

**Source:** https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

## 3. Skin Lesion Dataset

**Dataset:** HAM10000

**Classes:**
- Actinic keratoses
- Basal cell carcinoma
- Benign keratosis
- Dermatofibroma
- Melanoma
- Melanocytic nevi
- Vascular lesions

**Original image count:** 10,015

**Source:** https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

**License note:** HAM10000 has non-commercial-use restrictions. Review the original dataset terms before redistribution or commercial use.

## Dataset Preparation

The project includes:
- Image validity checks
- Exact duplicate detection
- Dataset manifest generation
- Class distribution analysis
- Train, validation and test split generation
- Split leakage checks

Original datasets remain hosted at their respective sources. This repository documents their use and stores project-generated materials where permitted.

**Total original image records: 59,545.**
