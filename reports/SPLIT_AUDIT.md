# Medical Diagnose — Data Split Audit

Random seed: 42

Original valid records: 38380

Records after exact deduplication: 38137

Redundant records removed: 243

Final records: 38137


## Split counts

| dataset     |   test |   train |   validation |
|:------------|-------:|--------:|-------------:|
| brain       |   1584 |    4343 |         1086 |
| respiratory |   3167 |   14777 |         3167 |
| skin        |   2008 |    6009 |         1996 |


## Leakage checks

- Exact image hashes do not cross splits.

- HAM10000 lesion IDs do not cross splits.

- Brain original Testing partition is preserved.

- All referenced image files exist.


## Limitations

- These are internal dataset splits, not external validation.

- The brain test partition follows the source dataset's original split.

- No clinical validation or patient-level multimodal linkage is established.
