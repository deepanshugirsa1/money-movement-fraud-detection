"""Raw files to clean tables: reject broken rows, keep one copy of each transfer."""
from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

RAW = ["transfers", "ach_returns", "logins", "accounts", "bank_links", "fraud_labels"]


def read_raw(spark: SparkSession, raw: Path) -> dict[str, DataFrame]:
    return {n: spark.read.parquet(str(raw / n)) for n in RAW}


def reject_reason() -> F.Column:
    need = ["transfer_id", "account_id", "event_ts", "bank_account_id", "device_id"]
    missing = F.greatest(*[F.col(c).isNull() for c in need])
    return (
        F.when(missing, "missing_field")
        .when(F.col("amount_cents").isNull() | (F.col("amount_cents") <= 0), "bad_amount")
        .when(~F.col("direction").isin("deposit", "withdrawal"), "unknown_direction")
        .when(~F.col("rail").isin("ach", "instant", "wire"), "unknown_rail")
    )


def clean_transfers(df: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Returns clean rows, quarantined rows and duplicate deliveries."""
    tagged = df.withColumn("reject_reason", reject_reason())
    bad = tagged.where("reject_reason is not null")
    w = Window.partitionBy("transfer_id").orderBy("event_ts", "account_id")
    ranked = tagged.where("reject_reason is null").drop("reject_reason").withColumn("_n", F.row_number().over(w))
    return ranked.where("_n = 1").drop("_n"), bad, ranked.where("_n > 1").drop("_n")
