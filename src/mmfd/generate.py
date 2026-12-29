"""Synthetic brokerage money movement with labeled fraud.

Three fraud patterns are planted, and so are the good customers who look like them:
families on one device, people with a new phone, quick withdrawals, bounced deposits,
forgotten passwords, and a few public devices. Fraudsters also skip steps at random.
The generator never reads the rule thresholds, so the rules are not graded on a
pattern they were handed.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import load

H = 3600.0
D = 86400.0
DEP, WDR = "deposit", "withdrawal"


class Ids:
    """Hands out new device and bank ids."""

    def __init__(self) -> None:
        self.next = 1

    def take(self, n: int) -> np.ndarray:
        out = np.arange(self.next, self.next + n, dtype=np.int64)
        self.next += n
        return out


def money(rng, n, median, sigma, lo=10.0, hi=50000.0):
    """Dollar amounts as integer cents, long tailed."""
    return np.round(np.clip(rng.lognormal(np.log(median), sigma, n), lo, hi) * 100).astype(np.int64)


def generate(n_accounts: int, seed: int, out: Path, cfg: dict) -> dict:
    rng = np.random.default_rng(seed)
    days = cfg["days"]
    end = days * D
    dev_ids, bank_ids = Ids(), Ids()
    A = np.arange(1, n_accounts + 1, dtype=np.int64)

    # ---- accounts, devices, banks -------------------------------------------------
    existing = rng.random(n_accounts) < 0.78
    created = np.where(existing, rng.uniform(-900, 0, n_accounts), rng.uniform(0, days - 8, n_accounts)) * D
    device = dev_ids.take(n_accounts)
    bank = bank_ids.take(n_accounts)
    # Households: neighbours in id order share a device, some also share a joint bank.
    pair = np.flatnonzero(rng.random(n_accounts // 2) < 0.13) * 2
    device[pair + 1] = device[pair]
    joint = pair[rng.random(len(pair)) < 0.35]
    bank[joint + 1] = bank[joint]
    # Larger families put three or four accounts on one device.
    fam = rng.choice(n_accounts - 4, n_accounts // 400, replace=False)
    fam_bank = rng.random(len(fam)) < 0.4  # and some of those pay out to one joint bank
    for off in (1, 2):
        device[fam + off] = device[fam]
        bank[fam[fam_bank] + off] = bank[fam[fam_bank]]
    # Small businesses and family trusts run several accounts through one bank.
    biz = rng.choice(n_accounts - 8, n_accounts // 900, replace=False)
    for off in range(1, 8):
        grp = biz[rng.random(len(biz)) < 0.55]
        bank[grp + off] = bank[grp]
    # Public devices in libraries and shops.
    pub = dev_ids.take(max(2, n_accounts // 20000))
    pub_users = rng.choice(n_accounts, len(pub) * 120, replace=False) if n_accounts > 2000 else np.array([], int)
    if len(pub_users):
        device[pub_users] = np.repeat(pub, 120)

    phone_change = np.where(rng.random(n_accounts) < 0.28, rng.uniform(0, days, n_accounts) * D, np.inf)
    phone_change = np.maximum(phone_change, created + 5 * D)
    device2 = dev_ids.take(n_accounts)
    bank_change = np.where(rng.random(n_accounts) < 0.14, rng.uniform(0, days, n_accounts) * D, np.inf)
    # Some people replace phone and bank in the same week.
    both = (rng.random(n_accounts) < 0.10) & np.isfinite(phone_change)
    bank_change = np.where(both, phone_change + rng.uniform(0, 3, n_accounts) * D, bank_change)
    bank_change = np.maximum(bank_change, created + 5 * D)
    bank2 = bank_ids.take(n_accounts)

    links = [(A, bank, created + rng.uniform(0, 1, n_accounts) * D)]
    has2 = bank_change < end
    links.append((A[has2], bank2[has2], bank_change[has2]))

    transfers: list[dict] = []

    def add(acct, ts, direction, rail, cents, bnk, dev, label="none", ret=None, code=None):
        n = len(acct)
        transfers.append(
            dict(
                account_id=np.asarray(acct, np.int64),
                ts=np.asarray(ts, float),
                direction=np.full(n, direction),
                rail=np.broadcast_to(np.asarray(rail), n).astype(object),
                amount_cents=np.asarray(cents, np.int64),
                bank_account_id=np.asarray(bnk, np.int64),
                device_id=np.asarray(dev, np.int64),
                label=np.full(n, label).astype(object),
                ret=np.full(n, np.nan) if ret is None else np.asarray(ret, float),
                code=np.full(n, "", object) if code is None else np.asarray(code, object),
            )
        )

    def dev_at(i, ts):
        return np.where(ts >= phone_change[i], device2[i], device[i])

    def bank_at(i, ts, p):
        return np.where((ts >= bank_change[i]) & (rng.random(len(i)) < p), bank2[i], bank[i])

    # ---- good customers -----------------------------------------------------------
    active = np.clip((end - np.maximum(created, 0)) / end, 0, 1)
    n_dep = rng.poisson(rng.gamma(1.3, 4.6, n_accounts) * active)
    i = np.repeat(np.arange(n_accounts), n_dep)
    lo = np.maximum(created[i], 0) + 2 * H
    ts = lo + rng.random(len(i)) * (end - lo)
    cents = money(rng, len(i), 260, 1.15)
    rail = rng.choice(["ach", "instant", "wire"], len(i), p=[0.86, 0.12, 0.02])
    bounced = (rail == "ach") & (rng.random(len(i)) < 0.008)
    ret = np.where(bounced, ts + rng.uniform(1.5, 4.5, len(i)) * D, np.nan)
    code = np.where(bounced, rng.choice(["R01", "R03", "R09"], len(i)), "").astype(object)
    add(A[i], ts, DEP, rail, cents, bank_at(i, ts, 0.5), dev_at(i, ts), ret=ret, code=code)

    quick = rng.random(len(i)) < 0.03  # changed their mind and took the money back
    j, tq = i[quick], ts[quick] + rng.uniform(0.5, 72, quick.sum()) * H
    add(A[j], tq, WDR, rng.choice(["ach", "instant"], len(j), p=[0.7, 0.3]),
        cents[quick] * rng.uniform(0.4, 1.0, len(j)), bank_at(j, tq, 0.5), dev_at(j, tq))

    n_w = rng.poisson(rng.gamma(1.1, 2.0, n_accounts) * active)
    i = np.repeat(np.arange(n_accounts), n_w)
    lo = np.maximum(created[i], 0) + 1 * D
    ts = lo + rng.random(len(i)) * (end - lo)
    add(A[i], ts, WDR, rng.choice(["ach", "instant", "wire"], len(i), p=[0.72, 0.25, 0.03]),
        money(rng, len(i), 330, 1.2), bank_at(i, ts, 0.6), dev_at(i, ts))

    # Moves to a new bank usually start with a withdrawal to it, often on a new phone.
    i = np.flatnonzero(has2 & (rng.random(n_accounts) < 0.45))
    ts = bank_change[i] + rng.uniform(0.2, 96, len(i)) * H
    add(A[i], ts, WDR, rng.choice(["ach", "instant"], len(i)), money(rng, len(i), 600, 1.1), bank2[i], dev_at(i, ts))

    fails: list[tuple] = []  # (account, ts, device)

    # ---- fraud 1: deposit, withdraw, then the deposit is returned -------------------
    n1 = max(6, int(n_accounts * 0.0045))
    i = rng.choice(n_accounts, n1, replace=False)
    fresh = rng.random(n1) < 0.7
    age = np.where(fresh, rng.uniform(0.2, 25, n1), rng.uniform(40, 400, n1)) * D
    start = np.maximum(created[i], 0) + np.where(fresh, age, rng.uniform(0, 1, n1) * D)
    start = np.minimum(np.maximum(start, rng.uniform(0, days - 8, n1) * D), (days - 7) * D)
    k = rng.integers(1, 5, n1)
    r = np.repeat(np.arange(n1), k)
    tdep = start[r] + rng.uniform(0, 20, len(r)) * H
    cdep = money(rng, len(r), 900, 0.7, 50, 9000)
    bad = rng.random(len(r)) < 0.93
    acct = i[r]
    add(A[acct], tdep, DEP, "ach", cdep, bank[acct], dev_at(acct, tdep),
        ret=np.where(bad, tdep + rng.uniform(2, 5, len(r)) * D, np.nan),
        code=np.where(bad, rng.choice(["R10", "R01", "R29"], len(r), p=[0.6, 0.25, 0.15]), ""))
    total = np.bincount(r, weights=cdep, minlength=n1)
    last = np.full(n1, -np.inf)
    np.maximum.at(last, r, tdep)
    parts = rng.integers(1, 4, n1)
    r2 = np.repeat(np.arange(n1), parts)
    tw = last[r2] + rng.gamma(1.6, 14, len(r2)) * H + 0.3 * H
    newbank = bank_ids.take(n1)
    diff = rng.random(n1) < 0.62
    dest = np.where(diff, newbank, bank[i])
    links.append((A[i][diff], newbank[diff], (last - rng.uniform(0.1, 30, n1) * H)[diff]))
    add(A[i[r2]], tw, WDR, rng.choice(["instant", "ach", "wire"], len(r2), p=[0.7, 0.24, 0.06]),
        total[r2] / parts[r2] * rng.uniform(0.55, 1.0, len(r2)), dest[r2], dev_at(i[r2], tw), "deposit_abuse")

    # ---- fraud 2: account takeover --------------------------------------------------
    old = np.flatnonzero(created < -20 * D)
    n2 = max(6, int(n_accounts * 0.0030))
    i = rng.choice(old, n2, replace=False)
    t0 = rng.uniform(1, days - 6, n2) * D
    spoof = rng.random(n2) < 0.12  # malware on the victim's own phone: no new device
    atk = np.where(spoof, dev_at(i, t0), dev_ids.take(n2))
    burst = np.where(rng.random(n2) < 0.55, rng.integers(3, 16, n2), 0)
    rb = np.repeat(np.arange(n2), burst)
    fails.append((A[i[rb]], t0[rb] - rng.uniform(0, 2, len(rb)) * H, atk[rb]))
    mule = bank_ids.take(max(2, n2 // 3))  # stolen money lands in a smaller set of banks
    dest = rng.choice(mule, n2)
    own = rng.random(n2) < 0.10
    dest = np.where(own, bank[i], dest)
    tl = t0 + rng.uniform(0.1, 20, n2) * H
    links.append((A[i][~own], dest[~own], tl[~own]))
    parts = rng.integers(1, 4, n2)
    r2 = np.repeat(np.arange(n2), parts)
    tw = tl[r2] + rng.gamma(1.3, 9, len(r2)) * H
    add(A[i[r2]], tw, WDR, rng.choice(["instant", "ach", "wire"], len(r2), p=[0.6, 0.25, 0.15]),
        money(rng, len(r2), 1700, 0.8, 100, 40000), dest[r2], atk[r2], "account_takeover")

    # ---- fraud 3: rings that pass money through many accounts -----------------------
    rings = max(3, n_accounts // 5000)
    for _ in range(rings):
        size = int(rng.integers(4, 13))
        t0 = rng.uniform(0, days - 10) * D
        i = rng.choice(np.flatnonzero((created < t0 - D) & (created > t0 - 250 * D)), size, replace=False)
        devs = dev_ids.take(max(1, size // 4))
        dests = bank_ids.take(max(1, size // 5))
        span = min(28 * D, end - t0 - 3 * D)
        m = rng.integers(2, 6, size)
        r = np.repeat(np.arange(size), m)
        tdep = t0 + rng.random(len(r)) * span
        c = money(rng, len(r), 1400, 0.5, 200, 9500)
        ddev = np.where(rng.random(len(r)) < 0.8, rng.choice(devs, len(r)), dev_at(i[r], tdep))
        add(A[i[r]], tdep, DEP, rng.choice(["instant", "ach"], len(r)), c, bank[i[r]], ddev)
        tw = tdep + rng.gamma(1.5, 18, len(r)) * H
        ds = rng.choice(dests, size)
        links.append((A[i], ds, np.full(size, t0) - rng.uniform(0, 24, size) * H))
        add(A[i[r]], tw, WDR, rng.choice(["instant", "wire", "ach"], len(r), p=[0.6, 0.15, 0.25]),
            c * rng.uniform(0.8, 0.98, len(r)), ds[r], ddev, "money_mule_ring")

    # ---- assemble -------------------------------------------------------------------
    t = {k: np.concatenate([x[k] for x in transfers]) for k in transfers[0]}
    keep = (t["ts"] >= 0) & (t["ts"] < end) & (t["amount_cents"] > 0)
    order = np.argsort(t["ts"][keep], kind="stable")
    t = {k: v[keep][order] for k, v in t.items()}
    n = len(t["ts"])
    tid = np.arange(1, n + 1, dtype=np.int64)

    # Logins: one before each transfer, plus sessions with no transfer.
    extra = rng.integers(0, n, int(n * 0.9))
    la = np.concatenate([t["account_id"], t["account_id"][extra]])
    lt = np.concatenate([t["ts"] - rng.uniform(20, 900, n), t["ts"][extra] + rng.uniform(0.5, 60, len(extra)) * D])
    ld = np.concatenate([t["device_id"], dev_at(t["account_id"][extra] - 1, lt[n:])])
    ok = rng.random(len(la)) > 0.035
    forgot = rng.integers(0, n, int(n * 0.004))  # real people mistyping a password
    rf = np.repeat(forgot, rng.integers(3, 9, len(forgot)))
    fails.append((t["account_id"][rf], t["ts"][rf] - rng.uniform(900, 4000, len(rf)), t["device_id"][rf]))
    la = np.concatenate([la] + [f[0] for f in fails])
    lt = np.concatenate([lt] + [f[1] for f in fails])
    ld = np.concatenate([ld] + [f[2] for f in fails])
    ok = np.concatenate([ok, np.zeros(len(la) - len(ok), bool)])
    m = (lt >= 0) & (lt < end)
    la, lt, ld, ok = la[m], lt[m], ld[m], ok[m]

    t0us = int(datetime.fromisoformat(cfg["start_date"]).replace(tzinfo=timezone.utc).timestamp() * 1e6)

    def stamp(sec):
        return pa.array((np.asarray(sec) * 1e6).astype(np.int64) + t0us, pa.timestamp("us", tz="UTC"))

    out.mkdir(parents=True, exist_ok=True)

    def write(name, table):
        (out / name).mkdir(exist_ok=True)
        pq.write_table(table, out / name / "part-000.parquet", row_group_size=500_000)

    # Delivery faults the pipeline has to survive: duplicates and broken rows.
    dup = rng.integers(0, n, int(n * 0.002))
    brk = rng.choice(n, max(3, int(n * 0.0004)), replace=False)
    idx = np.concatenate([np.arange(n), dup, brk])
    amt = t["amount_cents"][idx].copy()
    amt[n + len(dup):] = -1
    ids = tid[idx].copy()
    ids[n + len(dup):] = np.arange(n + 1, n + 1 + len(brk))
    write("transfers", pa.table({
        "transfer_id": ids, "account_id": t["account_id"][idx], "event_ts": stamp(t["ts"][idx]),
        "direction": t["direction"][idx].astype(str), "rail": t["rail"][idx].astype(str), "amount_cents": amt,
        "bank_account_id": t["bank_account_id"][idx], "device_id": t["device_id"][idx]}))
    rr = np.isfinite(t["ret"]) & (t["ret"] < end)
    write("ach_returns", pa.table({"transfer_id": tid[rr], "return_ts": stamp(t["ret"][rr]),
                                   "return_code": t["code"][rr].astype(str)}))
    write("logins", pa.table({"account_id": la, "event_ts": stamp(lt), "device_id": ld, "success": ok}))
    write("accounts", pa.table({"account_id": A, "created_ts": stamp(created)}))
    write("bank_links", pa.table({"account_id": np.concatenate([x[0] for x in links]),
                                  "bank_account_id": np.concatenate([x[1] for x in links]),
                                  "linked_ts": stamp(np.concatenate([x[2] for x in links]))}))
    f = t["label"] != "none"
    known = t["ts"][f] + rng.uniform(4, 21, f.sum()) * D  # investigators confirm later
    write("fraud_labels", pa.table({"transfer_id": tid[f], "fraud_type": t["label"][f].astype(str),
                                    "confirmed_ts": stamp(known)}))
    w = t["direction"] == WDR
    summary = {
        "seed": seed, "accounts": n_accounts, "transfers_delivered": int(len(idx)), "transfers_unique": int(n),
        "duplicates_planted": int(len(dup)), "broken_planted": int(len(brk)), "logins": int(len(la)),
        "withdrawals": int(w.sum()), "fraud_withdrawals": int(f.sum()),
        "fraud_rate_pct": round(100 * float(f.sum() / w.sum()), 3),
        "events_total": int(len(idx) + len(la) + rr.sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--accounts", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    a = p.parse_args()
    print(json.dumps(generate(a.accounts, a.seed, a.out, load()), indent=2))


if __name__ == "__main__":
    main()
