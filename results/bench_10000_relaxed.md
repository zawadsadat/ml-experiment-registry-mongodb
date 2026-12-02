# Benchmark — 10,000 runs (seed 0, durability: relaxed)

## Query latency (median ms; ✗ = wrong answer)

| query | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| point_read | 0.58 | 0.51 | 0.77 | 0.92 |
| eps_filter | 4.78 | 1.69 | 2.37 | 1.83 |
| multi_filter | 4.30 | 2.50 | 11.97 | 0.69 |
| eps_buckets | 5.08 | 3.44 | 12.22 | 0.72 |
| trajectory | 0.94 | 0.43 | 0.42 | 0.33 |
| absent_metrics | 3.52 | 1.46 | 49.61 | 44.33 |
| null_epsilon | 2.70 | 1.73 | 0.30 | 0.55 |

## Writes

| | mongo | jsonb | eav | wide |
|---|---|---|---|---|
| append, first 20 epochs (ms) | 0.688 | 0.409 | 0.341 | 0.264 |
| append, last 20 of 200 (ms) | 0.843 | 1.386 | 0.27 | 0.097 |
| insert undeclared method (ms) | 0.998 | 0.607 | 2.541 | 1.797 |
| needs schema change | False | False | False | True |

## Reconstruction fidelity (point read vs original document)

| system | fields lost | type changed (list/bool → string) | int came back as float |
|---|---|---|---|
| mongo | 0/200 | 0/200 | 0/200 |
| jsonb | 0/200 | 0/200 | 0/200 |
| eav | 0/200 | 44/200 (feature_set, rerank.enabled) | 200/200 (augment.magnitude, batch_size, clients, epochs, gallery_size, image_size) |
| wide | 13/200 (dp.epsilon, epsilon) | 26/200 (feature_set) | 0/200 |

## Storage and load

| system | load (s) | size incl. indexes (MB) |
|---|---|---|
| mongo | 3.27 | 13.94 |
| jsonb | 0.92 | 13.28 |
| eav | 8.61 | 125.02 |
| wide | 4.82 | 47.73 |

Wide table: 52 attribute columns, 77.4% of attribute cells NULL.

## Query plans

- **mongo** eps_filter: SUBPLAN → FETCH → OR → IXSCAN → IXSCAN
- **mongo** multi_filter: FETCH → OR → IXSCAN → IXSCAN
- **jsonb** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested)
- **jsonb** multi_filter: Bitmap Heap Scan → BitmapAnd → Bitmap Index Scan (jsonb_config_gin) → BitmapOr → Bitmap Index Scan (jsonb_eps_flat) → Bitmap Index Scan (jsonb_eps_nested) → Bitmap Index Scan (jsonb_method)
- **eav** eps_filter: Bitmap Heap Scan → Bitmap Index Scan (eav_attrs_num)
- **eav** multi_filter: Nested Loop → Nested Loop → Nested Loop → Index Scan (eav_attrs_num) → Index Scan (eav_runs_pkey) → Memoize → Index Scan (eav_attrs_pkey) → Index Scan (eav_attrs_pkey)
- **wide** eps_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (wide_eps_flat) → Bitmap Index Scan (wide_eps_nested)
- **wide** multi_filter: Bitmap Heap Scan → BitmapOr → Bitmap Index Scan (wide_eps_flat) → Bitmap Index Scan (wide_eps_nested)
