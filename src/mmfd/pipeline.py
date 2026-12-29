"""Raw files to scored withdrawals, marts, cases and a report."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from . import cases, checks, features, rules, silver
from .config import ROOT, load
from .spark import session

MARTS = ["mart_rule_performance", "mart_weekly", "mart_fraud_type"]


def run(raw_dir: Path, out: Path, artifacts: Path, cfg: dict) -> dict:
    t0 = time.time()
    spark = session()
    raw = silver.read_raw(spark, raw_dir)
    clean, bad, dup = silver.clean_transfers(raw["transfers"])
    clean.write.mode("overwrite").parquet(str(out / "silver_transfers"))
    bad.write.mode("overwrite").parquet(str(out / "quarantine_transfers"))
    clean = spark.read.parquet(str(out / "silver_transfers"))

    start = datetime.fromisoformat(cfg["start_date"]).replace(tzinfo=timezone.utc)
    day = lambda n: F.lit((start + timedelta(days=n)).strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp")  # noqa: E731
    tune_end = cfg["holdout_start_day"] - cfg["label_lag_days"]
    ts = F.col("event_ts")
    period = (
        F.when(ts < day(cfg["warmup_days"]), "warmup").when(ts < day(tune_end), "tuning")
        .when(ts < day(cfg["holdout_start_day"]), "gap").otherwise("holdout")
    )
    feats = features.build(clean, raw["logins"], raw["accounts"], raw["bank_links"], raw["fraud_labels"])
    (
        feats.join(raw["fraud_labels"].select("transfer_id", "fraud_type"), "transfer_id", "left")
        .withColumn("is_fraud", F.col("fraud_type").isNotNull()).withColumn("period", period)
        .write.mode("overwrite").parquet(str(out / "withdrawal_features"))
    )
    t_feat = time.time()
    table = spark.read.parquet(str(out / "withdrawal_features"))

    # Thresholds are chosen on the tuning period only.
    tune_df = table.where("period = 'tuning'").toPandas()
    chosen = rules.tune(tune_df, cfg)
    first = rules.starting(cfg)
    cap = cfg["shared_device_cap"]

    scored = rules.apply_spark(table, first, cap, "_start")
    scored = rules.apply_spark(scored, chosen, cap)
    names = [c["rule"] for c in chosen]
    scored = scored.withColumn(
        "rules_fired", F.array_compact(F.array(*[F.when(F.col(n), F.lit(n)) for n in names]))
    ).drop(*[c["rule"] + "_start" for c in first], *names)
    scored.write.mode("overwrite").parquet(str(out / "fct_withdrawal_decisions"))
    fct = spark.read.parquet(str(out / "fct_withdrawal_decisions"))

    results = checks.run(raw["transfers"], clean, bad, dup, fct)

    fct.createOrReplaceTempView("fct_withdrawal_decisions")
    marts: dict[str, pd.DataFrame] = {}
    artifacts.mkdir(parents=True, exist_ok=True)
    for m in MARTS:
        df = spark.sql((ROOT / "sql" / f"{m}.sql").read_text())
        df.write.mode("overwrite").parquet(str(out / m))
        marts[m] = spark.read.parquet(str(out / m)).toPandas()
        marts[m].to_csv(artifacts / f"{m}.csv", index=False)

    hold = fct.where("period = 'holdout'").toPandas()
    score = {
        "tuning": {"starting": rules.score(rules.apply(tune_df, first, cap).any(axis=1), tune_df, cfg["costs"]),
                   "tuned": rules.score(rules.apply(tune_df, chosen, cap).any(axis=1), tune_df, cfg["costs"])},
        "holdout": {"starting": rules.score(hold.held_start, hold, cfg["costs"]),
                    "tuned": rules.score(hold.held, hold, cfg["costs"])},
    }
    drafted = cases.build(hold[hold.held], cap)
    (artifacts / "cases_sample.json").write_text(json.dumps(drafted[:25], indent=2, default=str))

    src = json.loads((raw_dir / "summary.json").read_text())
    report = {
        "data": src, "thresholds": chosen, "score": score, "checks": results,
        "cases": {"holdout_cases": len(drafted), "holdout_holds": int(hold.held.sum()),
                  "multi_account_cases": sum(c["accounts"] > 1 for c in drafted)},
        "runtime_seconds": {"features": round(t_feat - t0, 1), "total": round(time.time() - t0, 1)},
    }
    (artifacts / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/out"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    a = p.parse_args()
    r = run(a.raw, a.out, a.artifacts, load())
    for name in ("starting", "tuned"):
        s = r["score"]["holdout"][name]
        print(f"{name:9} held {s['held']:>7,}  precision {s['precision']:.1%}  fraud dollars stopped "
              f"{s['usd_recall']:.1%}  good withdrawals held per 1,000: {s['good_held_per_1000']}")
    print(f"checks passed: {len(r['checks'])}   cases: {r['cases']['holdout_cases']:,}   "
          f"seconds: {r['runtime_seconds']['total']}")


if __name__ == "__main__":
    main()
