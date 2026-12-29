-- How much of each fraud pattern is stopped in the holdout period.
select
  fraud_type,
  count(*)                                                       as withdrawals,
  sum(if(held, 1, 0))                                            as caught,
  round(avg(if(held, 1.0, 0.0)), 4)                              as recall,
  round(sum(amount_cents) / 100, 2)                              as usd,
  round(sum(if(held, amount_cents, 0)) / sum(amount_cents), 4)   as usd_recall
from fct_withdrawal_decisions
where period = 'holdout' and is_fraud
group by fraud_type
order by usd desc
