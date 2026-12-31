# Complete Evaluation Package

This directory contains the reproducible held-out test evaluation for the three Medical Diagnose image-classification tasks.

- `project_summary.json` and `project_summary.csv`: project overview.
- `evaluation_report.md`: human-readable report.
- `evaluation_metadata.json`: hashes and reproducibility details.
- `predictions/`: per-image predictions with every class score.
- `respiratory/`, `brain/`, `skin/`: task-level metrics, class reports, confusion matrices and diagnostic plots.

This is an experimental, non-clinically-validated system. Softmax scores are not calibrated clinical probabilities.
