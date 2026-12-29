# Money Movement Fraud Detection

Every withdrawal from a brokerage account is a decision: send the money now, or hold it for a person to check. Holding too little lets fraud out. Holding too much blocks good customers from their own money.

This project scores each withdrawal with PySpark, chooses rule thresholds under a limit on good withdrawals held, measures the result on later data, and turns held withdrawals into cases for a person to review.

**All data is synthetic.** The numbers below show how the method behaves. They are not production results.

![Dashboard](docs/dashboard.png)

## Result

8.4 million events: 3.0 million transfers, 5.3 million logins, and the ACH returns. Results are for the last 60 days, which were not used to choose thresholds.

| | Starting rules | Tuned rules |
|---|---|---|
| Withdrawals held | 41,575 | **5,179** |
| Good withdrawals held, per 1,000 | 120.0 | **8.6** |
| Holds that were really fraud | 7.1% | **46.7%** |
| Fraud dollars stopped | 95.7% | **85.3%** |
| Net dollars kept, after review and friction costs | $3.25M | **$3.94M** |

The tradeoff is on purpose. The starting rules stop 10 points more fraud dollars, but they hold 12% of good withdrawals. The tuned rules cut those by 93%.

"Starting rules" are the same six rules with thresholds set by hand in `config/settings.yaml`. The dollar costs of a review ($8) and of holding a good customer ($25) are assumptions in the same file.

Two more random seeds, each generated and tuned from scratch, gave similar holdout results:

| Seed | Good withdrawals held, per 1,000 | Holds that were really fraud | Fraud dollars stopped |
|---|---|---|---|
| 42 (above) | 8.6 | 46.7% | 85.3% |
| 7 | 8.1 | 47.3% | 85.9% |
| 99 | 10.4 | 36.6% | 84.8% |

Seed 99 went slightly over the limit of 10 on the holdout period. The limit binds while tuning. It is not a guarantee about the future.

## The rules

| Rule | What it looks for |
|---|---|
| Unseasoned funds | Most of the withdrawal is ACH money that could still be returned |
| Account takeover | New device and new payout bank on an established account |
| Credential burst | Failed logins, then money out from a device not seen before |
| Shared destination | Several accounts pay out to one bank account |
| Shared device | Several accounts move money from one device |
| Linked to confirmed fraud | Shares a device or bank with an account already confirmed as fraud |

**Weakest spot:** deposit abuse. The rules stop 69% of those dollars, against 97% for mule rings and 90% for account takeover. A customer who deposits and changes their mind looks almost the same as someone whose deposit will bounce.

## How it works

```
raw files -> clean transfers -> features -> tune thresholds -> decisions -> 6 checks -> marts -> cases
             rejects and        PySpark     days 30 to 98      all rows                Spark SQL  drafted,
             duplicates counted                                                                   checked, reviewed
```

- **No peeking at the future.** Every feature uses only what was known when the money was requested. ACH returns and fraud confirmations count once they have arrived. One test deletes everything after a date, rebuilds, and requires earlier withdrawals to get identical features.
- **Tuning and judging are separate.** Thresholds use days 30 to 98. Results use days 120 to 179. The gap is there because fraud can take 21 days to confirm.
- **Good customers who look bad are in the data.** Families share devices and joint banks, small businesses run several accounts through one bank, people replace a phone and bank in the same week, and libraries have shared computers.
- **Same rule code everywhere.** Each rule runs on pandas while tuning and on Spark when scoring. A test checks that both agree.
- **Six checks stop a bad run:** every raw row accounted for, few rejects, one decision per withdrawal, money ties to the cent, no feature from the future, and every hold has a reason.

## Cases and the human step

Held withdrawals that share a payout bank or private device become one case. Each case gets numbered evidence and a short summary.

A checker rejects any summary that leaves out a citation, cites evidence that does not exist, uses a number not in the cited evidence, or tries to decide the outcome. A rejected summary is replaced by the template, and the reason is kept. Only a named reviewer can release or escalate a case, and each decision is added to a log.

```bash
python -m mmfd.cases review CASE-00001 --decision escalate --reviewer "Your name" --note "Twelve accounts, two payout banks"
```

The default summary writer is a template. Claude can write it instead with `pip install -e ".[claude]"`, an `ANTHROPIC_API_KEY`, and `python -m mmfd.cases draft-with-claude`. Its drafts go through the same checker.

## Run it

You need Python 3.10 or later and Java 17 or 21.

```bash
make install
make test        # 27 tests, about a minute
make demo        # about 420,000 events
make full        # about 8.4 million events, rewrites artifacts/
make dashboard   # reads the committed results, no Spark needed
```

On Windows, use WSL or Docker, because Spark needs extra Hadoop files to write locally on Windows:

```bash
docker build -t mmfd .
docker run --rm mmfd
```

The full scoring run took 75 seconds on 2 CPU cores with a 4 GB Spark driver.

## Limits

- The data is synthetic, and I planted the fraud patterns. Real fraud changes when rules change.
- About 0.9% of withdrawals are fraud here, which is probably higher than at a real brokerage. A lower rate would lower the share of holds that are really fraud.
- It runs in batch on one machine. A real hold decision needs these features in near real time.
- Tuning loads one period into memory with pandas.
- The Claude path has not been run against the live API. Tests cover the checker and the fallback with fake drafts.
