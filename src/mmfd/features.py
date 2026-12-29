"""One row per withdrawal, using only what was known when the money was requested.

Every feature comes from a window that ends just before the withdrawal, or from a
first-seen time that is not later than it. ACH returns and fraud labels arrive days
later, so they only count once they have actually arrived.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

HOUR = 3600 * 1_000_000  # times are whole microseconds, so "before" is exact
DAY = 24 * HOUR


def micros(col: str) -> F.Column:
    return F.unix_micros(F.col(col))


def _count_before(events: DataFrame, w: DataFrame, key: str, name: str) -> DataFrame:
    """How many `events` share `key` with each withdrawal and happened before it."""
    e = events.select(key, F.col("t"), F.lit(1).alias("is_event"), F.lit(None).cast("long").alias("transfer_id"))
    q = w.select(key, F.col("t"), F.lit(0).alias("is_event"), "transfer_id")
    win = Window.partitionBy(key).orderBy("t").rangeBetween(Window.unboundedPreceding, -1)
    return (
        e.unionByName(q)
        .withColumn(name, F.coalesce(F.sum("is_event").over(win), F.lit(0)))
        .where("is_event = 0")
        .select("transfer_id", name)
    )


def build(transfers: DataFrame, logins: DataFrame, accounts: DataFrame, bank_links: DataFrame,
          labels: DataFrame) -> DataFrame:
    tr = transfers.withColumn("t", micros("event_ts"))
    acct = Window.partitionBy("account_id").orderBy("t")
    past = acct.rangeBetween(Window.unboundedPreceding, -1)

    def last(days: int):
        return acct.rangeBetween(-days * DAY, -1)

    dep = F.col("direction") == "deposit"
    ach_dep = dep & (F.col("rail") == "ach")
    w = (
        tr.withColumn("ach_in_5d", F.coalesce(F.sum(F.when(ach_dep, F.col("amount_cents"))).over(last(5)), F.lit(0)))
        .withColumn("out_5d", F.coalesce(F.sum(F.when(~dep, F.col("amount_cents"))).over(last(5)), F.lit(0)))
        .withColumn("last_deposit_t", F.max(F.when(dep, F.col("t"))).over(past))
        .withColumn("withdrawals_before", F.count(F.when(~dep, 1)).over(past))
        .where("direction = 'withdrawal'")
        .withColumn("hours_since_deposit", (F.col("t") - F.col("last_deposit_t")) / HOUR)
        # Share of this withdrawal that is covered only by ACH money still inside its return window.
        .withColumn("unsettled_share", F.least(F.lit(1.0), F.greatest(F.lit(0.0),
                    (F.col("ach_in_5d") - F.col("out_5d")) / F.col("amount_cents"))))
        .select("transfer_id", "account_id", "event_ts", "t", "rail", "amount_cents", "bank_account_id",
                "device_id", "unsettled_share", "hours_since_deposit", "withdrawals_before")
    )

    lg = logins.withColumn("t", micros("event_ts"))
    seen = lg.select("account_id", "device_id", "t").unionByName(tr.select("account_id", "device_id", "t"))
    first_device = seen.groupBy("account_id", "device_id").agg(F.min("t").alias("t"))
    first_bank = (
        bank_links.withColumn("t", micros("linked_ts")).groupBy("account_id", "bank_account_id").agg(F.min("t").alias("t"))
    )

    f = (
        w.join(accounts.select("account_id", micros("created_ts").alias("created_t")), "account_id", "left")
        .join(first_device.withColumnRenamed("t", "device_t"), ["account_id", "device_id"], "left")
        .join(first_bank.withColumnRenamed("t", "bank_t"), ["account_id", "bank_account_id"], "left")
        .withColumn("account_age_days", (F.col("t") - F.col("created_t")) / DAY)
        .withColumn("device_age_hours", (F.col("t") - F.col("device_t")) / HOUR)
        .withColumn("bank_age_hours", (F.col("t") - F.col("bank_t")) / HOUR)
    )

    # Failed logins in the 24 hours before the withdrawal.
    fails = lg.where("not success").select("account_id", "t", F.lit(1).alias("is_event"),
                                           F.lit(None).cast("long").alias("transfer_id"))
    q = w.select("account_id", "t", F.lit(0).alias("is_event"), "transfer_id")
    failed = (
        fails.unionByName(q)
        .withColumn("failed_logins_24h", F.coalesce(F.sum("is_event").over(last(1)), F.lit(0)))
        .where("is_event = 0").select("transfer_id", "failed_logins_24h")
    )

    # Shared banks and devices: accounts already attached at that moment.
    on_bank = _count_before(first_bank, w, "bank_account_id", "accounts_on_bank")
    on_device = _count_before(first_device, w, "device_id", "accounts_on_device")

    # Accounts confirmed as fraud earlier on the same bank or device, not counting this account.
    conf = (
        labels.join(tr.select("transfer_id", "account_id", "bank_account_id", "device_id"), "transfer_id")
        .withColumn("t", micros("confirmed_ts"))
    )
    def confirmed(key: str, name: str) -> DataFrame:
        c = conf.groupBy(key, "account_id").agg(F.min("t").alias("t"))
        everyone = _count_before(c, w, key, "n_all")
        own = (
            w.select("transfer_id", "account_id", key, F.col("t").alias("wt"))
            .join(c, ["account_id", key]).where("t < wt").select("transfer_id", F.lit(1).alias("n_own"))
        )
        return everyone.join(own, "transfer_id", "left").select(
            "transfer_id", (F.col("n_all") - F.coalesce("n_own", F.lit(0))).alias(name))

    for extra in (failed, on_bank, on_device, confirmed("bank_account_id", "confirmed_on_bank"),
                  confirmed("device_id", "confirmed_on_device")):
        f = f.join(extra, "transfer_id", "left")
    return f.drop("created_t", "device_t", "bank_t", "t")


FEATURES = ["unsettled_share", "hours_since_deposit", "withdrawals_before", "account_age_days", "device_age_hours",
            "bank_age_hours", "failed_logins_24h", "accounts_on_bank", "accounts_on_device", "confirmed_on_bank",
            "confirmed_on_device"]
