"""The Postgres designs must return the same answers as the reference before
any of their timings mean anything. Skips if PostgreSQL is not reachable."""

from __future__ import annotations

import pytest

from compare import bench, pg


@pytest.fixture(scope="module")
def result():
    try:
        pg.ensure_database()
        pg.connect().close()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    return bench.bench_size(2000, seed=0, systems=["jsonb", "eav", "wide"], reads=50)


@pytest.mark.parametrize("query", ["point_read", "eps_filter", "multi_filter", "eps_buckets",
                                   "trajectory", "absent_metrics", "null_epsilon"])
def test_every_design_answers_correctly(result, query):
    wrong = [s for s, c in result["queries"][query].items() if not c["correct"]]
    assert not wrong, f"{query} wrong on {wrong}"


def test_jsonb_round_trips_documents_exactly(result):
    f = result["fidelity"]["jsonb"]
    assert f["runs_with_missing_fields"] == f["runs_with_retyped_fields"] == f["runs_with_int_as_float"] == 0


def test_wide_loses_present_null_and_needs_alter_table(result):
    assert result["fidelity"]["wide"]["runs_with_missing_fields"] > 0
    assert result["writes"]["wide"]["new_method_needs_schema_change"] is True
    assert result["writes"]["jsonb"]["new_method_needs_schema_change"] is False


def test_eav_turns_ints_into_floats(result):
    assert result["fidelity"]["eav"]["runs_with_int_as_float"] > 0


def test_jsonb_uses_both_partial_epsilon_indexes(result):
    plan = " ".join(result["plans"]["jsonb"]["eps_filter"])
    assert "jsonb_eps_flat" in plan and "jsonb_eps_nested" in plan
    assert "Seq Scan" not in plan
