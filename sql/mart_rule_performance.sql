-- One row per rule and period: what it catches, what it costs, and what only it catches.
with long as (
  select period, transfer_id, amount_cents, is_fraud, rules_fired, explode(rules_fired) as rule
  from fct_withdrawal_decisions
  where period in ('tuning', 'holdout')
),
totals as (
  select period, sum(if(is_fraud, 1, 0)) as fraud_n, sum(if(is_fraud, amount_cents, 0)) as fraud_cents
  from fct_withdrawal_decisions
  group by period
)
select
  l.period,
  l.rule,
  count(*)                                                        as held,
  sum(if(is_fraud, 1, 0))                                         as fraud_caught,
  sum(if(is_fraud, 0, 1))                                         as good_held,
  round(sum(if(is_fraud, 1, 0)) / count(*), 4)                    as precision,
  round(sum(if(is_fraud, 1, 0)) / max(t.fraud_n), 4)              as recall,
  round(sum(if(is_fraud, amount_cents, 0)) / 100, 2)              as fraud_usd_stopped,
  sum(if(is_fraud and size(rules_fired) = 1, 1, 0))               as fraud_only_this_rule
from long l
join totals t on t.period = l.period
group by l.period, l.rule
order by l.period, fraud_usd_stopped desc
