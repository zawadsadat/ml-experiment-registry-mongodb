# Experiment Registry for ML Runs on MongoDB

A registry that records machine-learning runs as they train and answers questions about them: which runs used a given setting, how a run's metrics changed, and what is training right now. Built on MongoDB, with a measured comparison against three PostgreSQL designs.

Final project for CISC 5640 NoSQL Database Systems, Fordham University, Fall 2026.
Authors: Muhammad Zawad Mahmud and Samiha Islam.

## The problem

Runs from different kinds of experiment record different things. A differentially private training run has a noise multiplier and a privacy budget ε; a retrieval evaluation has a gallery size and no training at all; a federated run has clients and rounds. The format also changes over time as logging code is updated.

In the 10,000-run dataset used here:

- 5 method families use 28 distinct configuration fields, and a run fills 5.9 of them on average (79% of cells would be empty as table columns).
- 3 schema versions coexist in one collection. Version 2 renamed the metric fields; version 3 moved the DP parameters into a nested block.
- 2,495 runs have no metrics at all, and 576 DP runs store ε as `null`.

## Design decisions

| Decision | Why |
| --- | --- |
| One run is one document | A run is read whole and updated atomically; runs average 3.2 KB |
| Configuration stored as written | Each method keeps its own fields and nesting; queries use dotted paths |
| Metrics embedded, appended with `$push` | One atomic write per epoch, no transaction; the array stays small |
| Experiments and artifacts referenced | They are unbounded or queried on their own |
| No migration between schema versions | Old runs are never rewritten; queries cover every layout (`$or`, `$ifNull`) |
| Absent and null treated differently | "Does not apply" and "no finite value" need different operators |
| Partial and sparse indexes | An index on a method-specific field only holds that method's runs |

## Requirements

- Python 3.12
- MongoDB 7 or newer, running as a replica set (change streams need one)
- PostgreSQL 16 or newer (only for the relational comparison)

The reported numbers were measured with MongoDB 9.0.8 and PostgreSQL 17.11, both installed natively with Homebrew on a MacBook Neo (Apple A18 Pro, 8 GB).

## Setup (macOS, Homebrew)

```bash
brew tap mongodb/brew
brew install mongodb/brew/mongodb-community postgresql@17
```

Make MongoDB a single-member replica set. Add these two lines to `/opt/homebrew/etc/mongod.conf`:

```yaml
replication:
  replSetName: rs0
```

Then start the services and initialise the replica set once:

```bash
brew services restart mongodb-community
mongosh --eval 'rs.initiate()'
brew services start postgresql@17
createdb registry
```

Install the Python dependencies and load the data:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m registry.load --runs 10000 --drop
python -m registry.cli summary
```

`docker compose up -d` also starts MongoDB and PostgreSQL, but the reported numbers come from the native install.

Connection settings can be overridden with `REGISTRY_MONGO_URI`, `REGISTRY_DB` and `REGISTRY_PG_DSN`.

## A short tour

Two runs of the same method under different schema versions, stored side by side:

```bash
python -m registry.cli show run_000039
python -m registry.cli show run_000005
```

One query across both layouts, and the plan MongoDB used (two partial-index scans, no wasted reads):

```bash
python -m registry.cli find-eps 1.0
python -m registry.cli explain eps 1.0
```

Metric names normalised at read time, and a census of flat, nested, null and absent fields per version:

```bash
python -m registry.cli trajectory run_000039 --last 3
python -m registry.cli trajectory run_000005 --last 3
python -m registry.cli versions
```

A run for a method the registry has never seen, logged live. Start the monitor in one terminal:

```bash
python -m registry.cli watch
```

and run these in a second one:

```bash
python -m registry.cli new-run --method quantum_annealer --experiment exp_new --config '{"qubits": 64, "anneal": {"schedule": "linear"}}' --id run_demo
python -m registry.cli simulate run_demo --epochs 8
python -m registry.cli delete run_demo
```

The monitor prints the insert, each `$push` by array slot (`metrics.1`, `metrics.2`, ...), the closing update and the delete.

Run `python -m registry.cli --help` for all 23 commands.

## Web page

```bash
streamlit run app.py
```

The page opens at `http://localhost:8501`. Buttons 1 to 5 are the demo steps and call the same query layer as the command-line tool. Button 6, Custom query, runs any filter typed as JSON, read-only, and shows the matching runs with the query plan. The page reads the connection string from `REGISTRY_MONGO_URI`, as an environment variable or a Streamlit secret.

## Tests

```bash
pytest -q
```

30 tests. Nineteen check the MongoDB queries against an independent Python computation over the same seeded data, including query plans, null versus absent, the write lifecycle and concurrent appends. Eleven check the PostgreSQL designs. The tests use their own database and skip if a server is not reachable.

## Relational comparison

```bash
python -m compare.bench --sizes 1000,10000,50000
python -m compare.bench --sizes 10000,50000 --durability relaxed
python -m compare.charts
```

The benchmark loads the same seeded data into MongoDB and into three PostgreSQL designs, and runs the same seven reads and two writes on each. Every answer is checked against the ground truth before its timing counts. Output goes to `results/`.

| Design | How a run is stored |
| --- | --- |
| MongoDB | One document per run |
| PG JSONB | Shared fields as columns; config, metrics and result as `jsonb`, with a GIN index and partial expression indexes |
| PG EAV | One row per run, attribute and value |
| PG wide | One column per flattened field (52 columns) |

### Results at 50,000 runs

Median read latency in ms, default settings:

| Query | MongoDB | PG JSONB | PG EAV | PG wide |
| --- | --- | --- | --- | --- |
| Point read (one run) | 0.48 | 0.52 | 1.11 | 0.95 |
| ε ≤ 1 filter, both layouts | 12.56 | 6.59 | 2.62 | 2.93 |
| Method + optimizer + batch + ε | 8.96 | 4.78 | 53.64 | 2.79 |
| Accuracy by ε bucket | 12.69 | 7.58 | 71.66 | 3.04 |
| Metric trajectory | 1.06 | 0.47 | 0.47 | 0.37 |
| Runs without metrics | 8.16 | 5.86 | 181.59 | 165.83 |
| DP runs with null ε | 3.36 | 10.04 | 0.77 | 1.75 |

Fidelity, writes and storage:

| | MongoDB | PG JSONB | PG EAV | PG wide |
| --- | --- | --- | --- | --- |
| Document read back exactly | yes | yes | integers become floats | loses null ε |
| New method | no change | no change | no change | `ALTER TABLE` |
| Append, epochs 1–20 / 181–200 (ms, relaxed durability) | 0.43 / 0.36 | 0.41 / 1.30 | 0.31 / 0.27 | 0.27 / 0.11 |
| Size with indexes (MB) | 68.5 | 63.8 | 624.6 | 235.8 |

What the numbers say:

- JSONB is a close alternative. It returns documents exactly, needs no schema change for a new method, uses similar space and answers most reads faster at this scale.
- EAV and wide tables are not realistic alternatives for this data.
- MongoDB keeps three advantages: appends that stay cheap as a run grows, built-in change streams, and partial indexes that are used without repeating their condition in the query.
- With default settings MongoDB took about 6 ms per append, because it waits for the journal to reach disk and PostgreSQL on macOS does not force the drive cache by default. The append row above uses relaxed durability on both.

Limits: one machine, one client thread, synthetic data that fits in memory, and timings that include driver overhead.

## Layout

| Path | What it is |
| --- | --- |
| `registry/families.py` | The five method families and three schema versions |
| `registry/generate.py` | Seeded synthetic data generator |
| `registry/indexes.py` | Index definitions, including the partial and sparse ones |
| `registry/queries.py` | All queries and writes: `build_*` returns the filter or pipeline, `run_*` executes it |
| `registry/load.py` | Loads data and builds indexes |
| `registry/cli.py` | Command-line tool |
| `app.py` | Web page: the five demo steps and a custom query box |
| `compare/pg.py` | The three PostgreSQL designs |
| `compare/bench.py` | The benchmark |
| `compare/charts.py` | Figures from the benchmark output |
| `tests/` | Correctness tests for MongoDB and PostgreSQL |
| `results/` | Benchmark output |
