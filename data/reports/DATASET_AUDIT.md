# Medical Diagnose — Dataset Audit Report

## 1. Audit Overview

Three medical image datasets were examined before model training.

| Dataset | Original Records | Valid Images |
|---|---:|---:|
| Respiratory X-ray | 42,330 | 42,330 |
| Brain MRI | 7,200 | 7,200 |
| Skin Lesions (HAM10000) | 10,015 | 10,015 |
| **Total** | **59,545** | **59,545** |

## 2. Image Integrity

- Total valid images: 59,545
- Invalid images: 0
- Duplicate hash groups: 242
- Records participating in duplicate groups: 545
- Redundant records removed: 303

## 3. Dataset-Specific Duplicate Findings

| Dataset | Duplicate Records |
|---|---:|
| Brain MRI | 340 |
| Respiratory X-ray | 201 |
| Skin Lesions | 4 |
| **Total** | **545** |

No conflicting labels were found among the audited duplicate groups.

## 4. HAM10000 Lesion Audit

- Unique lesion groups: 7,470
- Lesions with multiple images: 1,956
- Lesions with inconsistent diagnoses: 0
- Missing image matches: 0

## 5. Prepared Dataset

After removing 303 redundant records:

- Prepared image records: 59,242
- Training records: 40,189
- Validation records: 9,128
- Testing records: 9,925

## 6. Split Integrity

- No exact duplicate image hashes across splits within each dataset.
- No HAM10000 lesion groups shared across splits.
- Original Brain MRI test membership was preserved after duplicate removal.

## 7. Limitations

Exact-hash duplicate checks do not detect every possible near-duplicate image. Dataset provenance, licensing, and possible patient-level overlap require separate consideration.

These results describe dataset preparation and integrity checks, not clinical model performance.
