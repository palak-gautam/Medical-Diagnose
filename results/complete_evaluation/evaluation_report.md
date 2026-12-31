# Medical Diagnose — Complete Evaluation Report

**Evaluation date:** 2026-12-31

**Status:** Experimental research/demo evaluation. Not clinically validated.

## Evaluation coverage

- Expected test images: 6759
- Successfully evaluated: 6759
- Overall coverage: 100.00%

## Dataset-level results

| Dataset | Samples | Accuracy | Balanced accuracy | Macro F1 | Top-3 |
|---|---:|---:|---:|---:|---:|
| respiratory | 3167 | 0.9081 | 0.9146 | 0.9179 | 1.0000 |
| brain | 1584 | 0.9211 | 0.9196 | 0.9183 | 0.9811 |
| skin | 2008 | 0.6892 | 0.6217 | 0.5467 | 0.9387 |

## Per-task reports

### Respiratory

- Accuracy: 0.9081
- Balanced accuracy: 0.9146
- Macro precision: 0.9213
- Macro recall: 0.9146
- Macro F1: 0.9179
- Weighted F1: 0.9080
- Macro specificity: 0.9630
- Top-3 accuracy: 1.0000
- Macro ROC-AUC (OVR): 0.9849268016100045
- Macro PR-AUC: 0.9714076485663985
- Multiclass log loss: 0.24718405851980052
- Multiclass Brier score: 0.138208
- Expected calibration error: 0.015961

Detailed class metrics: `respiratory/per_class_metrics.csv`
Confusion matrix: `respiratory/confusion_matrix.png`
ROC curves: `respiratory/roc_curves.png`
Precision-recall curves: `respiratory/precision_recall_curves.png`
Reliability diagram: `respiratory/reliability_diagram.png`

### Brain

- Accuracy: 0.9211
- Balanced accuracy: 0.9196
- Macro precision: 0.9253
- Macro recall: 0.9196
- Macro F1: 0.9183
- Weighted F1: 0.9190
- Macro specificity: 0.9737
- Top-3 accuracy: 0.9811
- Macro ROC-AUC (OVR): 0.9817210221109696
- Macro PR-AUC: 0.9596867575710213
- Multiclass log loss: 0.3861782500266588
- Multiclass Brier score: 0.131760
- Expected calibration error: 0.040635

Detailed class metrics: `brain/per_class_metrics.csv`
Confusion matrix: `brain/confusion_matrix.png`
ROC curves: `brain/roc_curves.png`
Precision-recall curves: `brain/precision_recall_curves.png`
Reliability diagram: `brain/reliability_diagram.png`

### Skin

- Accuracy: 0.6892
- Balanced accuracy: 0.6217
- Macro precision: 0.5055
- Macro recall: 0.6217
- Macro F1: 0.5467
- Weighted F1: 0.7168
- Macro specificity: 0.9434
- Top-3 accuracy: 0.9387
- Macro ROC-AUC (OVR): 0.9237058348977596
- Macro PR-AUC: 0.6097153800579453
- Multiclass log loss: 0.7893806779604392
- Multiclass Brier score: 0.401591
- Expected calibration error: 0.058513

Detailed class metrics: `skin/per_class_metrics.csv`
Confusion matrix: `skin/confusion_matrix.png`
ROC curves: `skin/roc_curves.png`
Precision-recall curves: `skin/precision_recall_curves.png`
Reliability diagram: `skin/reliability_diagram.png`

## Cross-task summary

The three tasks have different class labels. Cross-task averages are descriptive summaries and do not represent one combined classifier.

- Unweighted mean accuracy: 0.8395
- Unweighted mean balanced accuracy: 0.8186
- Unweighted mean macro F1: 0.7943
- Sample-weighted accuracy: 0.8461

## Important limitations

- The evaluation uses held-out dataset images, not prospective clinical data.
- Softmax scores are uncalibrated and must not be interpreted as clinical confidence.
- Dataset class imbalance affects performance interpretation.
- Skin-lesion and brain-class performance varies across individual classes.
- Results do not establish clinical safety, diagnostic validity or generalization.

## Reproducibility

See `evaluation_metadata.json` for model bundle hashes, test manifest hash, preprocessing and evaluation configuration.
