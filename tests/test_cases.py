import json

import pandas as pd
import pytest

from mmfd import cases

EV = [
    {"id": "E1", "kind": "activity", "facts": {"withdrawals": 3, "total_usd": 4200.5, "accounts": 2}},
    {"id": "E2", "kind": "window", "facts": {"first": "2026-05-02", "last": "2026-05-04"}},
    {"id": "E3", "kind": "rules", "facts": {"shared_destination": 3}},
    {"id": "E4", "kind": "links", "facts": {"payout_banks": 1, "devices": 2, "most_accounts_on_one_bank": 6}},
    {"id": "E5", "kind": "history", "facts": {"earlier_confirmed_links": 1, "failed_logins_24h": 0}},
]


def test_template_always_passes_its_own_checker():
    assert cases.problems(cases.template_draft(EV), EV) == []


@pytest.mark.parametrize("bad, reason", [
    ("2 accounts moved $9,999.00 [E1].", "number not in the cited evidence"),
    ("Two devices were used.", "no evidence cited"),
    ("The accounts are linked [E9].", "does not exist"),
    ("6 accounts share a bank [E1].", "number not in the cited evidence"),
    ("Close the accounts [E1].", "decides or accuses"),
    ("", "empty draft"),
])
def test_bad_drafts_are_rejected(bad, reason):
    assert any(reason in p for p in cases.problems(bad, EV))


def test_rejected_draft_falls_back_and_says_why():
    def invents(_):
        return "2 accounts stole $1,000,000 [E1]."
    c = cases.draft_case(EV, invents)
    assert c["drafter"] == "template_draft" and c["rejected_draft_issues"]


def test_model_outage_does_not_lose_the_case():
    def down(_):
        raise TimeoutError
    c = cases.draft_case(EV, down)
    assert c["summary"] and "TimeoutError" in c["rejected_draft_issues"][0]


def held():
    ts = pd.Timestamp("2026-05-02")
    base = dict(event_ts=ts, amount_cents=1000, rules_fired=["shared_device"], accounts_on_bank=1, confirmed_on_bank=0,
                confirmed_on_device=0, failed_logins_24h=0)
    return pd.DataFrame([
        dict(transfer_id=1, account_id=1, bank_account_id=10, device_id=100, accounts_on_device=2, **base),
        dict(transfer_id=2, account_id=2, bank_account_id=11, device_id=100, accounts_on_device=2, **base),
        dict(transfer_id=3, account_id=3, bank_account_id=11, device_id=101, accounts_on_device=1, **base),
        dict(transfer_id=4, account_id=4, bank_account_id=12, device_id=999, accounts_on_device=120, **base),
        dict(transfer_id=5, account_id=5, bank_account_id=13, device_id=999, accounts_on_device=120, **base),
    ])


def test_linked_accounts_become_one_case_but_public_devices_do_not():
    got = sorted(c["transfer_ids"] for c in cases.build(held(), cap=40))
    assert got == [[1, 2, 3], [4], [5]]


def test_evidence_never_contains_the_label():
    text = json.dumps(cases.evidence(held().assign(is_fraud=True, fraud_type="secret_label")))
    assert "secret_label" not in text and "is_fraud" not in text


def test_only_a_named_person_can_close_a_case(tmp_path):
    log = tmp_path / "log.jsonl"
    c = cases.build(held(), cap=40)[0]
    assert c["status"] == "waiting_for_review"
    with pytest.raises(ValueError):
        cases.review(c, "escalate", " ", "note", log)
    with pytest.raises(ValueError):
        cases.review(c, "approve", "Ana", "note", log)
    cases.review(c, "escalate", "Ana", "Shared device across three accounts", log)
    with pytest.raises(ValueError):
        cases.review(c, "release", "Ana", "Changed my mind", log)
    assert c["status"] == "escalated" and len(log.read_text().splitlines()) == 1
