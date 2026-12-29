"""Checks that stop a run. A failed check raises before any mart is published."""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class CheckFailed(RuntimeError):
    pass


def run(raw: DataFrame, clean: DataFrame, bad: DataFrame, dup: DataFrame, decisions: DataFrame,
        max_reject_rate: float = 0.01) -> list[dict]:
    n_raw, n_clean, n_bad, n_dup = raw.count(), clean.count(), bad.count(), dup.count()
    wd = clean.where("direction = 'withdrawal'").agg(F.count("*").alias("n"), F.sum("amount_cents").alias("c")).first()
    d = decisions.agg(
        F.count("*").alias("n"), F.countDistinct("transfer_id").alias("ids"), F.sum("amount_cents").alias("c"),
        F.sum(F.when(F.col("device_age_hours").isNull() | (F.col("device_age_hours") < 0), 1).otherwise(0)).alias("dev"),
        F.sum(F.when(F.col("hours_since_deposit") <= 0, 1).otherwise(0)).alias("dep"),
        F.sum(F.when(F.col("account_age_days").isNull() | (F.col("account_age_days") < 0), 1).otherwise(0)).alias("acct"),
        F.sum(F.when(F.col("held") & (F.size("rules_fired") == 0), 1).otherwise(0)).alias("unexplained"),
    ).first()
    out = [
        ("every_raw_row_accounted_for", n_raw == n_clean + n_bad + n_dup, f"{n_raw} = {n_clean} + {n_bad} + {n_dup}"),
        ("reject_rate_in_limit", n_bad <= max_reject_rate * n_raw, f"{n_bad} of {n_raw}"),
        ("one_decision_per_withdrawal", d.n == d.ids == wd.n, f"{d.n} rows, {d.ids} ids, {wd.n} withdrawals"),
        ("money_ties_to_the_cent", d.c == wd.c, f"{d.c} vs {wd.c} cents"),
        ("no_feature_from_the_future", d.dev + d.dep + d.acct == 0, f"{d.dev + d.dep + d.acct} rows"),
        ("every_hold_has_a_reason", d.unexplained == 0, f"{d.unexplained} rows"),
    ]
    results = [{"check": n, "passed": bool(ok), "detail": det} for n, ok, det in out]
    failed = [r for r in results if not r["passed"]]
    if failed:
        raise CheckFailed("; ".join(f"{r['check']}: {r['detail']}" for r in failed))
    return results
