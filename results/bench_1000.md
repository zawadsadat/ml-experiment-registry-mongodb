# Benchmark — 1,000 runs (seed 0, durability: default)

## Query latency (median ms; ✗ = wrong answer)

| query | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| point_read | 0.67 | 0.53 | 0.75 | 0.95 |
| eps_filter | 1.25 | 0.30 | 0.32 | 0.39 |
| multi_filter | 1.87 | 0.67 | 2.96 | 0.25 |
| eps_buckets | 2.64 | 1.66 | 4.02 | 0.28 |
| trajectory | 1.13 | 0.56 | 0.60 | 0.29 |
| absent_metrics | 1.56 | 0.66 | 6.82 | 4.34 |
| null_epsilon | 1.71 | 0.36 | 0.18 | 0.21 |

## Writes

| | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| append, first 20 epochs (ms) | 6.423 | 0.514 | 0.413 | 0.382 |
| append, last 20 of 200 (ms) | 6.945 | 1.599 | 0.365 | 0.34 |
| insert undeclared method (ms) | 5.872 | 0.67 | 2.673 | 2.914 |
| needs schema change | False | False | False | True |

## Reconstruction fidelity (point read vs original document)

| system | fields lost | type changed (list/bool → string) | int came back as float |
|---|---|---|---|
| mongo | 0/200 | 0/200 | 0/200 |
| jsonb | 0/200 | 0/200 | 0/200 |
| eav | 0/200 | 45/200 (feature_set, rerank.enabled) | 200/200 (augment.magnitude, batch_size, clients, epochs, gallery_size, image_size) |
| wide | 13/200 (dp.epsilon, epsilon) | 24/200 (feature_set) | 0/200 |

## Storage and load

| system | load (s) | size incl. indexes (MB) |
|---|---|---|
| mongo | 2.12 | 1.43 |
| jsonb | 0.17 | 1.73 |
| eav | 0.8 | 13.58 |
| wide | 0.37 | 5.05 |

Wide table: 52 attribute columns, 77.3% of attribute cells NULL.

## Query plans

- **mongo** eps_filter: SUBPLAN → FETCH → OR → IXSCAN → IXSCAN
- **mongo** multi_filter: FETCH → OR → IXSCAN → IXSCAN
- **jsonb** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested)
- **jsonb** multi_filter: Bitmap Heap Scan → BitmapAnd → Bitmap Index Scan (jsonb_method) → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested) → Bitmap Index Scan (jsonb_config_gin)
- **eav** eps_filter: Bitmap Heap Scan → Bitmap Index Scan (eav_attrs_num)
- **eav** multi_filter: Nested Loop → Nested Loop → Nested Loop → Bitmap Heap Scan → Bitmap Index Scan (eav_attrs_num) → Memoize → Index Scan (eav_runs_pkey) → Index Scan (eav_attrs_pkey) → Index Scan (eav_attrs_pkey)
- **wide** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (wide_eps_flat) → Bitmap Index Scan (wide_eps_nested)
- **wide** multi_filter: Bitmap Heap Scan → Bitmap Index Scan (wide_method)
