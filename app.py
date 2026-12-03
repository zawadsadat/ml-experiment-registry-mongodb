"""Web page for the five demo steps, plus a custom query box.

    pip install streamlit
    streamlit run app.py

The five demo buttons call the same functions in registry/queries.py that the
command-line tool calls, against the same MongoDB database. The sixth button
runs any filter the visitor types, read-only.

The connection string comes from REGISTRY_MONGO_URI: an environment variable
locally, or an entry in Streamlit secrets when the page is deployed.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import time

import streamlit as st
from pymongo.errors import PyMongoError

from registry import queries as Q
from registry.db import RUNS, get_db

V1_RUN, V3_RUN, DEMO_RUN = "run_000039", "run_000005", "run_demo"
STEPS = [
    "1 · Two shapes, one collection",
    "2 · One query across both layouts",
    "3 · Metrics renamed at read time",
    "4 · Null is not absent",
    "5 · A new method, logged live",
    "6 · Custom query",
]

# Custom query: starting points, operators that are refused, and limits.
EXAMPLES = {
    "FedAvg runs with heavily skewed clients": {"method": "fedavg", "config.non_iid_alpha": {"$lte": 0.1}},
    "Attack runs with 16 or more shadow models": {"config.shadow_models": {"$gte": 16}},
    "Failed runs in the DP sweep": {"status": "failed", "experiment_id": "exp_dp_sweep"},
    "Runs on one dataset (no index on this field)": {"dataset": "chestxray"},
}
BLOCKED_OPERATORS = {"$where", "$function", "$accumulator"}
QUERY_TIME_LIMIT_MS = 5000

st.set_page_config(page_title="Experiment Registry", layout="wide")


@st.cache_resource
def database():
    try:
        uri = st.secrets.get("REGISTRY_MONGO_URI")
    except Exception:  # no secrets file, which is the normal case on a laptop
        uri = None
    return get_db(uri)


def show_json(obj) -> None:
    st.code(json.dumps(obj, indent=2, default=str), language="json")


def collapsed(doc: dict) -> dict:
    """A run with the middle of its metrics array folded, as the CLI shows it."""
    doc = dict(doc)
    m = doc.get("metrics")
    if m and len(m) > 4:
        doc["metrics"] = m[:2] + [f"... {len(m) - 4} more epochs ..."] + m[-2:]
    return doc


def describe(change: dict) -> str:
    """One line per change-stream event, in the same form as the CLI's watch."""
    op = change["operationType"]
    rid = change.get("documentKey", {}).get("_id")
    if op == "insert":
        d = change.get("fullDocument") or {}
        return f"INSERT  {rid}  method={d.get('method')}  status={d.get('status')}"
    if op == "update":
        fields = list(change["updateDescription"]["updatedFields"].keys())
        shown = ", ".join(fields[:3]) + (" ..." if len(fields) > 3 else "")
        status = (change.get("fullDocument") or {}).get("status")
        return f"UPDATE  {rid}  [{shown}]  status={status}"
    if op == "delete":
        return f"DELETE  {rid}"
    return f"{op.upper()}  {rid}"


def drain(stream, log: list[str], wait: float = 2.0) -> None:
    """Move the events caused by the last write from the stream into the log."""
    if stream is None:
        return
    deadline, seen = time.time() + wait, False
    while time.time() < deadline:
        change = stream.try_next()
        if change is None:
            if seen:
                return
            continue
        seen = True
        log.append(describe(change))


# ------------------------------------------------------------------ steps
def step_shapes(db) -> None:
    st.caption("Two runs of the same method, written under different schema versions. "
               "Both are in the runs collection, and neither has been rewritten.")
    left, right = st.columns(2)
    for col, run_id, note in ((left, V1_RUN, "Schema v1: ε directly in config, metrics named loss / acc"),
                              (right, V3_RUN, "Schema v3: ε under config.dp, metrics named train_loss / val_acc")):
        with col:
            doc = Q.run_q1(db, run_id)
            st.markdown(f"**{run_id}** · {note}")
            if doc:
                show_json(collapsed(doc))
            else:
                st.error(f"no run {run_id}")


def step_epsilon(db) -> None:
    max_eps = st.number_input("Largest ε to include", value=1.0, min_value=0.1, step=0.5)
    filt = Q.build_q3_epsilon(max_eps)
    st.caption("One filter covers both places ε can live. Each branch of the $or has its own partial index.")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Filter**")
        show_json(filt)
        rows = []
        for r in db[RUNS].find(filt, {"metrics": 0}).sort("_id", 1).limit(10):
            c = r["config"]
            nested = "dp" in c
            rows.append({"run": r["_id"], "version": r["schema_version"],
                         "epsilon": c["dp"]["epsilon"] if nested else c.get("epsilon"),
                         "layout": "nested (v3)" if nested else "flat (v1/v2)", "status": r["status"]})
        st.markdown("**First 10 matching runs**")
        st.dataframe(rows, hide_index=True, width="stretch")
    with right:
        total = db[RUNS].count_documents(filt)
        nested = db[RUNS].count_documents(filt["$or"][0])
        flat = db[RUNS].count_documents(filt["$or"][1])
        a, b, c = st.columns(3)
        a.metric("Runs matched", f"{total:,}")
        b.metric("Flat (v1/v2)", f"{flat:,}")
        c.metric("Nested (v3)", f"{nested:,}")
        st.markdown("**Query plan**")
        plan = Q.explain_find(db, filt)
        st.write(" → ".join(plan["stages"]))
        st.write("Indexes used: " + ", ".join(f"`{i}`" for i in plan["indexes_used"]))
        d, e, f = st.columns(3)
        d.metric("Keys examined", f"{plan['keys_examined']:,}")
        e.metric("Documents examined", f"{plan['docs_examined']:,}")
        f.metric("Returned", f"{plan['returned']:,}")
        st.caption(f"Server execution time: {plan['millis']} ms")


def step_trajectory(db) -> None:
    last = st.slider("Epochs to show", 3, 10, 3)
    st.caption("The two runs store their metrics under different names. The query renames them "
               "as it reads, so both come back in one shape. Nothing stored is changed.")
    left, right = st.columns(2)
    for col, run_id in ((left, V1_RUN), (right, V3_RUN)):
        with col:
            out = Q.run_q5(db, run_id, last)
            stored = db[RUNS].find_one({"_id": run_id}, {"metrics": {"$slice": 1}})
            names = ", ".join(k for k in (stored or {}).get("metrics", [{}])[0] if k != "epoch")
            if not out:
                st.error(f"no run {run_id}")
                continue
            st.markdown(f"**{run_id}** · schema v{out['schema_version']} · {out['epochs_recorded']} epochs")
            st.write(f"Stored on disk as: `{names}`")
            st.dataframe(out["trajectory"], hide_index=True, width="stretch")


def step_census(db) -> None:
    st.caption("One row per schema version. dp_null_epsilon counts runs that have ε with a null value; "
               "with_environment shows where the environment block is absent altogether.")
    rows = [{"version": r["_id"], **{k: v for k, v in r.items() if k != "_id"}} for r in Q.run_q10(db)]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.markdown("Null and absent need different operators: `{$type: \"null\"}` for a stored null, "
                "`{$exists: false}` for a missing field.")


def step_live(db) -> None:
    st.caption("A run for a method the registry has never seen. It is inserted with no schema change, "
               "then each epoch is appended with one $push while a change stream reports every write.")
    c1, c2, c3 = st.columns([2, 3, 1])
    method = c1.text_input("Method", "quantum_annealer")
    config_text = c2.text_input("Config (JSON)", '{"qubits": 64, "anneal": {"schedule": "linear"}}')
    epochs = c3.number_input("Epochs", 1, 20, 8)
    delete_after = st.checkbox("Delete the run afterwards", value=True)

    if st.button("Create the run and train it", type="primary"):
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError as exc:
            st.error(f"Config is not valid JSON: {exc}")
            return
        Q.delete_run(db, DEMO_RUN)
        left, right = st.columns(2)
        left.markdown("**Change stream** (what a monitor sees)")
        right.markdown("**The run document** (metrics as they arrive)")
        log_box, table_box = left.empty(), right.empty()
        log: list[str] = []

        try:
            stream = db[RUNS].watch([{"$match": {"documentKey._id": DEMO_RUN}}],
                                    full_document="updateLookup", max_await_time_ms=100)
        except Exception as exc:  # not a replica set, or no permission
            stream = None
            log.append(f"(change stream unavailable: {exc})")

        def refresh() -> None:
            drain(stream, log)
            log_box.code("\n".join(log) or "waiting ...", language="text")
            doc = Q.run_q1(db, DEMO_RUN)
            if doc:
                table_box.dataframe(doc.get("metrics", []), hide_index=True, width="stretch")

        now = lambda: dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        Q.insert_run(db, {"_id": DEMO_RUN, "experiment_id": "exp_new", "method": method,
                          "dataset": "unspecified", "status": "running", "created_at": now(),
                          "schema_version": 3, "config": config})
        refresh()
        rng, acc, loss = random.Random(), 0.05, 2.3
        for epoch in range(1, int(epochs) + 1):
            acc = min(0.95, acc + (0.9 - acc) * 0.18 + rng.gauss(0, 0.01))
            loss = max(0.05, loss * 0.88 + rng.gauss(0, 0.02))
            Q.append_metric(db, DEMO_RUN, {"epoch": epoch, "train_loss": round(loss, 4), "val_acc": round(acc, 4)})
            refresh()
            time.sleep(0.3)
        Q.finish_run(db, DEMO_RUN, {"best_val_acc": round(acc, 4)}, now())
        refresh()
        final = Q.run_q1(db, DEMO_RUN)
        if delete_after:
            Q.delete_run(db, DEMO_RUN)
            drain(stream, log)
            log_box.code("\n".join(log), language="text")
        if stream is not None:
            stream.close()
        st.success(f"Run finished with status “{final['status']}” and {len(final['metrics'])} epochs. "
                   f"Method “{method}” needed no schema change.")


def blocked_in(node) -> set[str]:
    """Operators in a filter that would run JavaScript on the server."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key in BLOCKED_OPERATORS:
                found.add(key)
            found |= blocked_in(value)
    elif isinstance(node, list):
        for item in node:
            found |= blocked_in(item)
    return found


def compact(value) -> str:
    return json.dumps(value, default=str, separators=(",", ":")) if value is not None else ""


def pick_example() -> None:
    choice = st.session_state.custom_example
    if choice in EXAMPLES:
        st.session_state.custom_filter = json.dumps(EXAMPLES[choice], indent=2)


def step_custom(db) -> None:
    st.caption("Type any MongoDB filter as JSON. It is passed to find on the runs collection, so it can "
               "only read. The plan beside the results shows whether an index served it.")
    first = next(iter(EXAMPLES))
    if "custom_filter" not in st.session_state:
        st.session_state.custom_filter = json.dumps(EXAMPLES[first], indent=2)
    c1, c2 = st.columns([4, 1])
    c1.selectbox("Start from an example", list(EXAMPLES), key="custom_example", on_change=pick_example)
    limit = c2.number_input("Rows to show", 1, 50, 10)
    text = st.text_area("Filter (JSON)", key="custom_filter", height=170)

    if not st.button("Run query", type="primary"):
        return
    try:
        filt = json.loads(text)
    except json.JSONDecodeError as exc:
        st.error(f"The filter is not valid JSON: {exc}")
        return
    if not isinstance(filt, dict):
        st.error("The filter must be a JSON object, for example {\"method\": \"fedavg\"}.")
        return
    blocked = blocked_in(filt)
    if blocked:
        st.error("Not allowed here: " + ", ".join(sorted(blocked)) + ". These run JavaScript on the server.")
        return

    try:
        total = db[RUNS].count_documents(filt, maxTimeMS=QUERY_TIME_LIMIT_MS)
        docs = list(db[RUNS].find(filt, {"metrics": 0}).sort("_id", 1)
                    .limit(int(limit)).max_time_ms(QUERY_TIME_LIMIT_MS))
        plan = Q.explain_find(db, filt)
    except PyMongoError as exc:
        st.error(f"MongoDB rejected the query: {exc}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**First {len(docs)} of {total:,} matching runs**")
        st.dataframe([{"run": d["_id"], "method": d.get("method"), "version": d.get("schema_version"),
                       "status": d.get("status"), "dataset": d.get("dataset"),
                       "config": compact(d.get("config")), "result": compact(d.get("result"))}
                      for d in docs], hide_index=True, width="stretch")
    with right:
        a, b, c = st.columns(3)
        a.metric("Runs matched", f"{total:,}")
        b.metric("Keys examined", f"{plan['keys_examined']:,}")
        c.metric("Documents examined", f"{plan['docs_examined']:,}")
        st.markdown("**Query plan**")
        st.write(" → ".join(plan["stages"]))
        if plan["indexes_used"]:
            st.write("Indexes used: " + ", ".join(f"`{i}`" for i in plan["indexes_used"]))
        else:
            st.write("No index used. MongoDB read every run to answer this.")
        st.caption(f"Server execution time: {plan['millis']} ms")


# ------------------------------------------------------------------- page
st.title("Experiment Registry")
try:
    db = database()
    db.client.admin.command("ping")
    n_runs = db[RUNS].estimated_document_count()
except Exception as exc:
    st.error(f"Cannot reach MongoDB: {exc}")
    st.stop()

st.caption(f"MongoDB · database “{db.name}” · {n_runs:,} runs · every button runs a live query")

if "step" not in st.session_state:
    st.session_state.step = 0
for i, (col, label) in enumerate(zip(st.columns(len(STEPS)), STEPS)):
    if col.button(label, width="stretch", type="primary" if st.session_state.step == i else "secondary"):
        st.session_state.step = i
        st.rerun()

st.subheader(STEPS[st.session_state.step])
[step_shapes, step_epsilon, step_trajectory, step_census, step_live, step_custom][st.session_state.step](db)
