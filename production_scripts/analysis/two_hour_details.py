"""Two measurements the two-hour comparison needs beyond the scorer, as the 7,055 kWh second read reported them (FROM-DELL17-797):
(1) the service-life difference over the pairs in which BOTH modules retired, since a censored module's 25 years is a lower bound;
(2) state of health, two-hour minus baseline, at every year end among paired modules observed in both arms, from the year-end tables.
Sage 24, STEVE_ASUS, 2026-09-29. Reads scoring_6100/ only; writes scoring_6100/two_hour_details.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(__file__).resolve().parent / "scoring_6100"
b = pd.read_csv(S / "baseline_module_summary.csv").sort_values("id").reset_index(drop=True)
t = pd.read_csv(S / "two_hour_module_summary.csv").sort_values("id").reset_index(drop=True)
assert b.id.tolist() == t.id.tolist() == list(range(1000)) and np.array_equal(b.asset_seed.to_numpy(), t.asset_seed.to_numpy())
both = b.retired.to_numpy(bool) & t.retired.to_numpy(bool)
dl = (t.lifespan_years - b.lifespan_years).to_numpy(float)
ratio = (t.lifespan_years / b.lifespan_years).to_numpy(float)
rb = (b.revenue / b.lifespan_years).to_numpy(float)
rt = (t.revenue / t.lifespan_years).to_numpy(float)
out = {"pairs": 1000, "both_retired": int(both.sum()), "two_hour_censored": int(t.right_censored.sum()),
       "life_difference_years_where_both_retired": {"mean": float(dl[both].mean()), "min": float(dl[both].min()), "max": float(dl[both].max()), "positive": int((dl[both] > 0).sum())},
       "life_ratio_where_both_retired_mean": float(ratio[both].mean()),
       "life_difference_years_all_pairs_censored_at_25": float(dl.mean()),
       "two_hour_median_life_years": float(np.median(t.lifespan_years)), "two_hour_capped_mean_life_years_lower_bound": float(t.lifespan_years.mean()),
       "two_hour_mean_life_of_retired_only_biased_low": float(t.lifespan_years[t.retired].mean()),
       "revenue_per_service_year_usd": {"two_hour_mean": float(rt.mean()), "baseline_mean": float(rb.mean()), "ratio_of_means": float(rt.mean() / rb.mean())},
       "total_revenue_difference_usd_where_both_retired": float((t.revenue - b.revenue).to_numpy(float)[both].mean())}
yb = pd.read_csv(S / "year_end_6100_baseline.csv")
yt = pd.read_csv(S / "year_end_6100_two_hour.csv")
m = yb.merge(yt, on=["id", "year"], suffixes=("_b", "_t"))
rows = []
for y in range(1, 26):
    k = m[(m.year == y) & m.observed_b & m.observed_t]
    if len(k) == 0:
        rows.append({"year": y, "paired_observed_modules": 0})
        continue
    dsoh = (k.soh_t - k.soh_b).to_numpy(float)
    rows.append({"year": y, "paired_observed_modules": int(len(k)), "mean_soh_two_hour_minus_baseline": float(dsoh.mean()),
                 "modules_two_hour_lower": int((dsoh < 0).sum()), "modules_two_hour_higher": int((dsoh > 0).sum()),
                 "mean_calendar_loss_difference": float((k.q_loss_cal_t - k.q_loss_cal_b).mean()), "mean_cycling_loss_difference": float((k.q_loss_cyc_t - k.q_loss_cyc_b).mean())})
out["year_end_soh_two_hour_minus_baseline"] = rows
lower_years = [r["year"] for r in rows if r.get("paired_observed_modules") and r["mean_soh_two_hour_minus_baseline"] < 0]
out["year_ends_where_two_hour_holds_less_capacity_on_average"] = lower_years
(S / "two_hour_details.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps({k: v for k, v in out.items() if k != "year_end_soh_two_hour_minus_baseline"}, indent=1))
for r in rows[:17]:
    print(r)
