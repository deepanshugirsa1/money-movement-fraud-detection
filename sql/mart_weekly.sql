-- Weekly money and customer view, starting with whole weeks after the warm-up month.
select
  date_trunc('week', event_ts)                                                     as week,
  min(period)                                                                      as period,
  count(*)                                                                         as withdrawals,
  sum(if(held, 1, 0))                                                              as held,
  sum(if(is_fraud, 1, 0))                                                          as fraud,
  round(sum(if(is_fraud, amount_cents, 0)) / 100, 2)                               as fraud_usd,
  round(sum(if(is_fraud and held, amount_cents, 0)) / 100, 2)                      as fraud_usd_stopped,
  round(1000 * sum(if(held and not is_fraud, 1, 0)) / sum(if(is_fraud, 0, 1)), 2)  as good_held_per_1000,
  round(1000 * sum(if(held_start and not is_fraud, 1, 0)) / sum(if(is_fraud, 0, 1)), 2) as good_held_per_1000_start
from fct_withdrawal_decisions
where period <> 'warmup'
group by 1
having count(distinct to_date(event_ts)) = 7
order by 1
