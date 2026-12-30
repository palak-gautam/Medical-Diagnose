# Dataset Audit Report

## Audit status

The corrected image audit has been completed.

The respiratory dataset scan includes original X-ray images only.
Segmentation masks were explicitly excluded.

## Dataset totals

| Dataset | Valid image records |
|---|---:|
| Respiratory | 21,165 |
| Brain MRI | 7,200 |
| Skin (HAM10000) | 10,015 |
| **Total** | **38,380** |

All 38,380 audited image records passed image validation.
No invalid images were found.

## Class distribution

### Respiratory

| Class | Images |
|---|---:|
| COVID | 3,616 |
| Lung_Opacity | 6,012 |
| Normal | 10,192 |
| Viral Pneumonia | 1,345 |

### Brain MRI

| Class | Images |
|---|---:|
| Glioma | 1,800 |
| Meningioma | 1,800 |
| No Tumor | 1,800 |
| Pituitary | 1,800 |

### HAM10000

| Class | Images |
|---|---:|
| akiec | 327 |
| bcc | 514 |
| bkl | 1,099 |
| df | 115 |
| mel | 1,113 |
| nv | 6,705 |
| vasc | 142 |

## Duplicate analysis

- Exact duplicate groups: 197
- Records participating in duplicate groups: 440
- Redundant copies identified: 243

These figures describe exact file-content duplicates identified by SHA-256.
They do not represent the final training-set exclusions.

## HAM10000 lesion grouping

- Image records: 10,015
- Unique lesion identifiers: 7,470
- Lesions with multiple images: 1,956

Lesion-level grouping should be respected during dataset splitting
to reduce the risk of images from the same lesion appearing in
different data partitions.

## Audit artifacts

Detailed machine-readable files are stored in:

`reports/dataset_audit/`

- `image_manifest.csv`
- `exact_duplicates.csv`
- `ham10000_lesion_groups.csv`

The image manifest uses dataset-relative paths. The original datasets
must be downloaded separately using the sources documented in
`data/DATASET_SOURCES.md`.

## Important limitations

This audit verifies image readability, records dataset labels,
identifies exact duplicates, and records HAM10000 lesion groups.

It does not establish clinical validity, model performance,
or the suitability of every label for medical diagnosis.

The counts above are audited source-image counts, not final
post-deduplication or train/validation/test split counts.
