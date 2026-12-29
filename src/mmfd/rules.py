"""Explainable rules, their scores and how thresholds are chosen.

Each rule is written with plain comparisons, so the same function runs on a pandas table
while tuning and on a Spark table when scoring every withdrawal.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def unseasoned_funds(f, p, cap):
    return ((f.unsettled_share >= p["min_unsettled_share"]) & (f.hours_since_deposit <= p["max_hours_since_deposit"])
            & (f.account_age_days <= p["max_account_age_days"]) & (f.bank_age_hours <= p["max_bank_age_hours"])
            & (f.amount_cents >= p["min_amount_usd"] * 100))


def account_takeover(f, p, cap):
    return ((f.device_age_hours <= p["max_device_age_hours"]) & (f.bank_age_hours <= p["max_bank_age_hours"])
            & (f.account_age_days >= 14) & (f.amount_cents >= p["min_amount_usd"] * 100))


def credential_burst(f, p, cap):
    return (f.failed_logins_24h >= p["min_failed_logins"]) & (f.device_age_hours <= p["max_device_age_hours"])


def shared_destination(f, p, cap):
    return f.accounts_on_bank >= p["min_accounts_on_bank"]


def shared_device(f, p, cap):
    return f.accounts_on_device.between(p["min_accounts_on_device"], cap)


def linked_to_confirmed_fraud(f, p, cap):
    k = p["min_confirmed_links"]
    both = (f.accounts_on_device <= cap) & (f.confirmed_on_bank + f.confirmed_on_device >= k)
    return both | (f.confirmed_on_bank >= k)


RULES = {r.__name__: r for r in (unseasoned_funds, account_takeover, credential_burst, shared_destination,
                                 shared_device, linked_to_confirmed_fraud)}


def score(hit, f: pd.DataFrame, costs: dict) -> dict:
    """Money and customer impact of holding the rows in `hit`."""
    hit = np.asarray(hit, bool)
    fraud = f.is_fraud.to_numpy()
    amt = f.amount_cents.to_numpy()
    tp, fp = int((hit & fraud).sum()), int((hit & ~fraud).sum())
    n_f, n_g = int(fraud.sum()), int((~fraud).sum())
    stopped = int(amt[hit & fraud].sum())
    total = int(amt[fraud].sum())
    cost = (tp + fp) * costs["review_usd"] + fp * costs["friction_usd"]
    return {
        "held": tp + fp, "fraud_caught": tp, "good_held": fp,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / n_f, 4) if n_f else None,
        "good_held_per_1000": round(1000 * fp / n_g, 2) if n_g else None,
        "fraud_usd_stopped": round(stopped / 100, 2), "fraud_usd_total": round(total / 100, 2),
        "usd_recall": round(stopped / total, 4) if total else None,
        "net_usd": round(stopped / 100 - cost, 2),
    }


def grid(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, v)) for v in itertools.product(*(spec[k] for k in keys))]


def tune(f: pd.DataFrame, cfg: dict) -> list[dict]:
    """Pick rules and thresholds that keep the most money, inside a limit on good customers held.

    Rules are added one at a time while they pay for themselves. Then each rule's thresholds
    are revisited with the others fixed, until nothing improves.
    """
    cap, costs, limit = cfg["shared_device_cap"], cfg["costs"], cfg["max_good_held_per_1000"]
    fraud = f.is_fraud.to_numpy()
    good = ~fraud
    usd = np.where(fraud, f.amount_cents.to_numpy() / 100, 0.0)
    value = np.where(fraud, usd - costs["review_usd"], -costs["review_usd"] - costs["friction_usd"])
    budget = limit / 1000 * good.sum()
    options = {n: [(p, np.asarray(RULES[n](f, p, cap), bool)) for p in grid(s["grid"])]
               for n, s in cfg["rules"].items()}

    def best_for(name, others):
        rest = ~others
        room = budget - (others & good).sum()
        found = (0.0, None, None)
        for p, m in options[name]:
            new = m & rest
            if (new & good).sum() <= room:
                gain = value[new].sum()
                if gain > found[0]:
                    found = (gain, p, m)
        return found

    chosen: dict[str, tuple] = {}

    def union(skip=None):
        out = np.zeros(len(f), bool)
        for n, (_, m) in chosen.items():
            if n != skip:
                out |= m
        return out

    for _ in range(12):
        before = value[union()].sum()
        for n in list(chosen):
            gain, p, m = best_for(n, union(n))
            chosen.pop(n)
            if p is not None:
                chosen[n] = (p, m)
        adds = [(*best_for(n, union()), n) for n in options if n not in chosen]
        adds = [a for a in adds if a[1] is not None]
        if adds:
            top = max(adds, key=lambda a: a[0])
            chosen[top[3]] = (top[1], top[2])
        if value[union()].sum() <= before + 1e-6:
            break
    return [{"rule": n, "params": p} for n, (p, _) in chosen.items()]


def starting(cfg: dict) -> list[dict]:
    """The hand-set thresholds the tuned set is compared with."""
    return [{"rule": n, "params": s["start"]} for n, s in cfg["rules"].items()]


def apply(f: pd.DataFrame, chosen: list[dict], cap: int) -> pd.DataFrame:
    return pd.DataFrame({c["rule"]: np.asarray(RULES[c["rule"]](f, c["params"], cap), bool) for c in chosen},
                        index=f.index)


def apply_spark(df: DataFrame, chosen: list[dict], cap: int, suffix: str = "") -> DataFrame:
    """Adds one true or false column per rule, plus `held` when any rule fires."""
    names = [c["rule"] + suffix for c in chosen]
    for c, name in zip(chosen, names):
        df = df.withColumn(name, F.coalesce(RULES[c["rule"]](df, c["params"], cap), F.lit(False)))
    held = F.lit(False)
    for name in names:
        held = held | F.col(name)
    return df.withColumn("held" + suffix, held)
