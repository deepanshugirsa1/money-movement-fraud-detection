import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from mmfd import checks, features, pipeline, rules, silver
from mmfd.generate import generate

T0 = datetime(2026, 3, 1, tzinfo=timezone.utc)


def at(hours):
    return T0 + timedelta(hours=hours)


def test_generator_repeats_exactly(tmp_path, cfg):
    a, b = generate(1500, 3, tmp_path / "a", cfg), generate(1500, 3, tmp_path / "b", cfg)
    assert a == b
    x, y = (pd.read_parquet(tmp_path / d / "transfers") for d in "ab")
    pd.testing.assert_frame_equal(x, y)


def test_duplicates_and_broken_rows_are_removed_and_counted(raw, summary):
    clean, bad, dup = silver.clean_transfers(raw["transfers"])
    assert clean.count() == summary["transfers_unique"]
    assert bad.count() == summary["broken_planted"]
    assert dup.count() == summary["duplicates_planted"]


def small(spark):
    """One account, one ACH deposit, a failed login, then a withdrawal to a shared bank."""
    tr = spark.createDataFrame(
        [(1, 10, at(0), "deposit", "ach", 100_000, 500, 900), (2, 10, at(10), "withdrawal", "instant", 80_000, 501, 901),
         (3, 11, at(5), "withdrawal", "ach", 5_000, 501, 902), (4, 10, at(30), "deposit", "ach", 999_999, 500, 900)],
        "transfer_id long, account_id long, event_ts timestamp, direction string, rail string, amount_cents long, "
        "bank_account_id long, device_id long")
    lg = spark.createDataFrame([(10, at(9), 901, False), (10, at(9.5), 901, True), (10, at(20), 901, False)],
                               "account_id long, event_ts timestamp, device_id long, success boolean")
    ac = spark.createDataFrame([(10, at(-240)), (11, at(-2400))], "account_id long, created_ts timestamp")
    bl = spark.createDataFrame([(10, 500, at(-240)), (10, 501, at(8)), (11, 501, at(-100)), (12, 501, at(50))],
                               "account_id long, bank_account_id long, linked_ts timestamp")
    lb = spark.createDataFrame([(3, "x", at(7))], "transfer_id long, fraud_type string, confirmed_ts timestamp")
    return tr, lg, ac, bl, lb


def test_features_match_a_hand_worked_example(spark):
    r = features.build(*small(spark)).where("transfer_id = 2").first()
    assert r.unsettled_share == 1.0            # $1,000 of ACH covers all of an $800 withdrawal
    assert r.hours_since_deposit == pytest.approx(10)
    assert r.account_age_days == pytest.approx(10 + 10 / 24)
    assert r.device_age_hours == pytest.approx(1)
    assert r.bank_age_hours == pytest.approx(2)
    assert r.failed_logins_24h == 1            # the failure after the withdrawal does not count
    assert r.accounts_on_bank == 2             # account 12 links later, so it does not count
    assert r.confirmed_on_bank == 1            # account 11 was confirmed before this withdrawal


def test_confirmations_count_only_after_they_arrive(spark):
    tr, lg, ac, bl, _ = small(spark)
    late = spark.createDataFrame([(3, "x", at(11))], "transfer_id long, fraud_type string, confirmed_ts timestamp")
    assert features.build(tr, lg, ac, bl, late).where("transfer_id = 2").first().confirmed_on_bank == 0


def test_an_account_does_not_flag_itself(spark):
    tr, lg, ac, bl, _ = small(spark)
    own = spark.createDataFrame([(3, "x", at(5.5))], "transfer_id long, fraud_type string, confirmed_ts timestamp")
    more = tr.union(spark.createDataFrame([(5, 11, at(12), "withdrawal", "ach", 5_000, 501, 902)], tr.schema))
    assert features.build(more, lg, ac, bl, own).where("transfer_id = 5").first().confirmed_on_bank == 0


def test_deleting_the_future_changes_nothing(raw, feats):
    """Rebuild with every event after day 90 removed. Earlier withdrawals must score the same."""
    cut = F.lit("2026-04-01 00:00:00").cast("timestamp")
    clean, _, _ = silver.clean_transfers(raw["transfers"])
    past = features.build(
        clean.where(F.col("event_ts") < cut), raw["logins"].where(F.col("event_ts") < cut),
        raw["accounts"].where(F.col("created_ts") < cut), raw["bank_links"].where(F.col("linked_ts") < cut),
        raw["fraud_labels"].where(F.col("confirmed_ts") < cut)).toPandas()
    full = feats.where(F.col("event_ts") < cut).toPandas()
    a, b = (d.sort_values("transfer_id").reset_index(drop=True)[["transfer_id"] + features.FEATURES] for d in (past, full))
    assert len(a) > 1000
    pd.testing.assert_frame_equal(a, b)


def test_rules_agree_on_pandas_and_spark(feats, cfg):
    first = rules.starting(cfg)
    s = rules.apply_spark(feats, first, cfg["shared_device_cap"]).toPandas()
    p = rules.apply(s, first, cfg["shared_device_cap"])
    for c in first:
        assert (s[c["rule"]].to_numpy(bool) == p[c["rule"]].to_numpy()).all(), c["rule"]
    assert p.any(axis=1).any()


def test_public_devices_are_not_called_rings():
    f = pd.DataFrame({"accounts_on_device": [2, 5, 120]})
    assert list(rules.shared_device(f, {"min_accounts_on_device": 4}, 40)) == [False, True, False]


def test_score_by_hand():
    f = pd.DataFrame({"is_fraud": [True, True, False, False], "amount_cents": [10_000, 30_000, 5_000, 5_000]})
    s = rules.score([True, False, True, False], f, {"review_usd": 8, "friction_usd": 25})
    assert (s["precision"], s["recall"], s["usd_recall"]) == (0.5, 0.5, 0.25)
    assert s["good_held_per_1000"] == 500 and s["net_usd"] == 100 - 16 - 25


def test_tuner_respects_the_customer_limit(raw, feats, cfg):
    f = feats.join(raw["fraud_labels"].select("transfer_id", "fraud_type"), "transfer_id", "left").toPandas()
    f["is_fraud"] = f.fraud_type.notna()
    chosen = rules.tune(f, cfg)
    s = rules.score(rules.apply(f, chosen, cfg["shared_device_cap"]).any(axis=1), f, cfg["costs"])
    assert chosen and s["good_held_per_1000"] <= cfg["max_good_held_per_1000"]
    none = rules.tune(f, {**cfg, "max_good_held_per_1000": 0})
    if none:
        s0 = rules.score(rules.apply(f, none, cfg["shared_device_cap"]).any(axis=1), f, cfg["costs"])
        assert s0["good_held"] == 0


@pytest.fixture(scope="module")
def finished(raw_dir, tmp_path_factory, cfg, spark):
    out, art = tmp_path_factory.mktemp("out"), tmp_path_factory.mktemp("art")
    return pipeline.run(raw_dir, out, art, cfg), out, art


def test_full_run_publishes_marts_that_tie(finished, spark):
    report, out, art = finished
    assert all(c["passed"] for c in report["checks"]) and len(report["checks"]) == 6
    ty = pd.read_csv(art / "mart_fraud_type.csv")
    tuned = report["score"]["holdout"]["tuned"]
    assert ty.caught.sum() == tuned["fraud_caught"]
    assert ty.usd.sum() == pytest.approx(tuned["fraud_usd_total"], abs=0.05)
    held = spark.read.parquet(str(out / "fct_withdrawal_decisions")).where("held and period = 'holdout'").count()
    listed = [i for c in json.loads((art / "cases_sample.json").read_text()) for i in c["transfer_ids"]]
    assert held == report["cases"]["holdout_holds"] and len(listed) == len(set(listed))


@pytest.mark.parametrize("break_it, expected", [
    (lambda d: d.union(d.limit(1)), "one_decision_per_withdrawal"),
    (lambda d: d.withColumn("amount_cents", F.col("amount_cents") + 1), "money_ties_to_the_cent"),
    (lambda d: d.withColumn("device_age_hours", F.lit(-1.0)), "no_feature_from_the_future"),
    (lambda d: d.withColumn("held", F.lit(True)), "every_hold_has_a_reason"),
])
def test_checks_stop_a_damaged_table(raw, finished, spark, break_it, expected):
    _, out, _ = finished
    clean, bad, dup = silver.clean_transfers(raw["transfers"])
    good = spark.read.parquet(str(out / "fct_withdrawal_decisions"))
    with pytest.raises(checks.CheckFailed, match=expected):
        checks.run(raw["transfers"], clean, bad, dup, break_it(good))
    assert np.all([r["passed"] for r in checks.run(raw["transfers"], clean, bad, dup, good)])
