# Benchmark — 50,000 runs (seed 0, durability: relaxed)

## Query latency (median ms; ✗ = wrong answer)

| query | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| point_read | 0.45 | 0.58 | 0.97 | 0.94 |
| eps_filter | 12.78 | 4.83 | 2.65 | 2.87 |
| multi_filter | 8.49 | 4.67 | 53.03 | 2.84 |
| eps_buckets | 12.46 | 7.63 | 70.75 | 3.04 |
| trajectory | 1.02 | 0.47 | 0.47 | 0.35 |
| absent_metrics | 8.50 | 5.59 | 219.25 | 180.30 |
| null_epsilon | 3.48 | 13.84 | 0.89 | 2.04 |

## Writes

| | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| append, first 20 epochs (ms) | 0.433 | 0.415 | 0.307 | 0.272 |
| append, last 20 of 200 (ms) | 0.362 | 1.295 | 0.27 | 0.111 |
| insert undeclared method (ms) | 1.878 | 0.705 | 4.399 | 3.875 |
| needs schema change | False | False | False | True |

## Reconstruction fidelity (point read vs original document)

| system | fields lost | type changed (list/bool → string) | int came back as float |
|---|---|---|---|
| mongo | 0/200 | 0/200 | 0/200 |
| jsonb | 0/200 | 0/200 | 0/200 |
| eav | 0/200 | 47/200 (feature_set, rerank.enabled) | 200/200 (augment.magnitude, batch_size, clients, epochs, gallery_size, image_size) |
| wide | 10/200 (dp.epsilon, epsilon) | 30/200 (feature_set) | 0/200 |

## Storage and load

| system | load (s) | size incl. indexes (MB) |
|---|---|---|
| mongo | 8.94 | 68.07 |
| jsonb | 4.41 | 63.79 |
| eav | 41.31 | 624.58 |
| wide | 20.36 | 235.8 |

Wide table: 52 attribute columns, 77.4% of attribute cells NULL.

## Query plans

- **mongo** eps_filter: SUBPLAN → FETCH → OR → IXSCAN → IXSCAN
- **mongo** multi_filter: FETCH → OR → IXSCAN → IXSCAN
- **jsonb** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested)
- **jsonb** multi_filter: Bitmap Heap Scan → BitmapAnd → Bitmap Index Scan (jsonb_config_gin) → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested) → Bitmap Index Scan (jsonb_method)
- **eav** eps_filter: Bitmap Heap Scan → Bitmap Index Scan (eav_attrs_num)
- **eav** multi_filter: Nested Loop → Nested Loop → Nested Loop → Index Scan (eav_attrs_num) → Index Scan (eav_runs_pkey) → Index Scan (eav_attrs_pkey) → Index Scan (eav_attrs_pkey)
- **wide** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (wide_eps_flat) → Bitmap Index Scan (wide_eps_nested)
- **wide** multi_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (wide_eps_flat) → Bitmap Index Scan (wide_eps_nested)
