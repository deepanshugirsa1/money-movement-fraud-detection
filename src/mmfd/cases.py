"""Group held withdrawals into cases, draft a summary, check it, and wait for a person.

The drafter can be the built-in template or Claude. Either way the draft goes through the
same checker, and nothing is closed until a named reviewer records a decision.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

# A draft describes evidence. It never decides, accuses, or takes action.
FORBIDDEN = re.compile(r"\b(close[ds]?|freeze|frozen|ban(?:ned)?|guilty|criminals?|fraudsters?|terminate[ds]?|"
                       r"confirmed fraud by|must be blocked|file a SAR)\b", re.I)
CITE = re.compile(r"\[(E\d+)\]")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def group(held: pd.DataFrame, cap: int) -> pd.Series:
    """Case number per row. Accounts that share a payout bank or a private device are one case."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, d, n in zip(held.account_id, held.bank_account_id, held.device_id, held.accounts_on_device):
        parent[find(("bank", b))] = find(("acct", a))
        if n <= cap:
            parent[find(("dev", d))] = find(("acct", a))
    return held.account_id.map(lambda a: find(("acct", a)))


def evidence(g: pd.DataFrame) -> list[dict]:
    """Numbered facts. Fraud labels are not used, because a reviewer would not have them yet."""
    fired = g.rules_fired.explode().value_counts()
    rows = [
        ("activity", {"withdrawals": len(g), "total_usd": round(int(g.amount_cents.sum()) / 100, 2),
                      "accounts": int(g.account_id.nunique())}),
        ("window", {"first": g.event_ts.min().strftime("%Y-%m-%d"), "last": g.event_ts.max().strftime("%Y-%m-%d")}),
        ("rules", {k: int(v) for k, v in fired.items()}),
        ("links", {"payout_banks": int(g.bank_account_id.nunique()), "devices": int(g.device_id.nunique()),
                   "most_accounts_on_one_bank": int(g.accounts_on_bank.max())}),
        ("history", {"earlier_confirmed_links": int((g.confirmed_on_bank + g.confirmed_on_device).max()),
                     "failed_logins_24h": int(g.failed_logins_24h.max())}),
    ]
    return [{"id": f"E{i}", "kind": k, "facts": f} for i, (k, f) in enumerate(rows, 1)]


def template_draft(ev: list[dict]) -> str:
    a, w, r, k, h = (e["facts"] for e in ev)
    top = ", ".join(f"{rule.replace('_', ' ')} ({n})" for rule, n in r.items())
    out = [
        f"{a['accounts']} account(s) requested {a['withdrawals']} withdrawal(s) worth ${a['total_usd']:,.2f} [E1].",
        f"The activity ran from {w['first']} to {w['last']} [E2].",
        f"Rules that held the money: {top} [E3].",
        f"The money was headed to {k['payout_banks']} bank account(s) from {k['devices']} device(s) [E4].",
    ]
    if h["earlier_confirmed_links"]:
        out.append(f"These accounts share a bank or device with {h['earlier_confirmed_links']} earlier "
                   "confirmed account(s) [E5].")
    return "\n".join(out)


def claude_draft(ev: list[dict]) -> str:
    """Optional. Needs `pip install anthropic` and ANTHROPIC_API_KEY."""
    import anthropic

    prompt = (
        "Summarize this withdrawal review for a fraud analyst in at most five sentences, one per line. "
        "End every sentence with the evidence it uses, like [E1]. Use only numbers that appear in the "
        "evidence. Describe what happened. Do not decide the outcome or suggest an action.\n\n" + json.dumps(ev)
    )
    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("MMFD_MODEL", "claude-sonnet-5-6"), max_tokens=500,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def _numbers(value) -> set[float]:
    if isinstance(value, dict):
        return set().union(*(_numbers(v) for v in value.values())) if value else set()
    return {float(x.replace(",", "")) for x in NUMBER.findall(str(value))}


def problems(draft: str, ev: list[dict]) -> list[str]:
    """Everything wrong with a draft. An empty list means it may go to a reviewer."""
    known = {e["id"]: e["facts"] for e in ev}
    found = []
    lines = [x.strip() for x in draft.splitlines() if x.strip()]
    if not lines:
        return ["empty draft"]
    for i, line in enumerate(lines, 1):
        cited = CITE.findall(line)
        if not cited:
            found.append(f"line {i}: no evidence cited")
        missing = [c for c in cited if c not in known]
        if missing:
            found.append(f"line {i}: cites evidence that does not exist: {', '.join(missing)}")
        allowed = set().union(*(_numbers(known[c]) for c in cited if c in known)) if cited else set()
        wrong = _numbers(CITE.sub("", line)) - allowed
        if wrong:
            found.append(f"line {i}: number not in the cited evidence: {', '.join(f'{x:g}' for x in sorted(wrong))}")
        if FORBIDDEN.search(line):
            found.append(f"line {i}: decides or accuses instead of describing")
    return found


def draft_case(ev: list[dict], drafter: Callable[[list[dict]], str]) -> dict:
    """Use the draft only if it passes. Otherwise fall back to the template and record why."""
    try:
        text = drafter(ev)
        issues = problems(text, ev)
    except Exception as exc:  # a model outage must not lose the case
        text, issues = "", [f"drafter failed: {type(exc).__name__}"]
    if not issues:
        return {"summary": text, "drafter": drafter.__name__, "rejected_draft_issues": []}
    return {"summary": template_draft(ev), "drafter": "template_draft", "rejected_draft_issues": issues}


def build(held: pd.DataFrame, cap: int, drafter: Callable[[list[dict]], str] = template_draft) -> list[dict]:
    if held.empty:
        return []
    out = []
    for _, g in held.groupby(group(held, cap), sort=False):
        ev = evidence(g)
        out.append({"accounts": int(g.account_id.nunique()), "total_usd": ev[0]["facts"]["total_usd"],
                    "status": "waiting_for_review", "transfer_ids": sorted(int(x) for x in g.transfer_id),
                    "evidence": ev, **draft_case(ev, drafter)})
    out.sort(key=lambda c: (-c["total_usd"], c["transfer_ids"][0]))
    for i, c in enumerate(out, 1):
        c["case_id"] = f"CASE-{i:05d}"
    return out


def review(case: dict, decision: str, reviewer: str, note: str, log: Path) -> dict:
    """The only way a case leaves review. Adds one line to an append-only log."""
    if decision not in ("release", "escalate"):
        raise ValueError("decision must be release or escalate")
    if not reviewer.strip() or not note.strip():
        raise ValueError("a reviewer name and a note are required")
    if case["status"] != "waiting_for_review":
        raise ValueError(f"{case['case_id']} was already reviewed")
    case["status"] = {"release": "released", "escalate": "escalated"}[decision]
    line = {"case_id": case["case_id"], "decision": decision, "reviewer": reviewer, "note": note,
            "transfer_ids": case["transfer_ids"], "at": datetime.now(timezone.utc).isoformat()}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        fh.write(json.dumps(line) + "\n")
    return case


def main() -> None:
    p = argparse.ArgumentParser(description="Draft cases again with Claude, or record a review.")
    p.add_argument("--file", type=Path, default=Path("artifacts/cases_sample.json"))
    p.add_argument("--log", type=Path, default=Path("data/out/review_log.jsonl"))
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft-with-claude")
    d.add_argument("--limit", type=int, default=5)
    r = sub.add_parser("review")
    r.add_argument("case_id")
    r.add_argument("--decision", required=True)
    r.add_argument("--reviewer", required=True)
    r.add_argument("--note", required=True)
    a = p.parse_args()
    items = json.loads(a.file.read_text())
    if a.cmd == "draft-with-claude":
        for c in items[: a.limit]:
            c.update(draft_case(c["evidence"], claude_draft))
            print(f"\n{c['case_id']}  drafter={c['drafter']}  issues={c['rejected_draft_issues']}\n{c['summary']}")
    else:
        case = next(c for c in items if c["case_id"] == a.case_id)
        review(case, a.decision, a.reviewer, a.note, a.log)
        a.file.write_text(json.dumps(items, indent=2))
        print(f"{case['case_id']} is now {case['status']}")


if __name__ == "__main__":
    main()
