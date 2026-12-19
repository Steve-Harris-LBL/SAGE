# -*- coding: utf-8 -*-
"""First reads and PLAN.md predictions for the 6,100 kWh / total-loss-charge fleets, second run (Sage 24, STEVE_ASUS, 2026-09-29).

Copy of SAGE_production_25C_80_20260929/asus/score_prod_fleets.py. What differs: this paragraph; a FOURTH reassigned global, EXPECTED_NOTEBOOK,
set to the release notebook, because analyze_completed.py pins the 25 C notebook d3f910ef; the output folder (scoring_6100/); the author;
the predictions, which are this campaign's P-6100-2, 3, 4 and 6 (PLAN.md) with the same expressions as P-NEW2 to P-NEW4; and one addition,
the per-module comparison with the 7,055 kWh production fleets of the same arm, paired by module id after the module-draw and environment
digests have been shown equal across the two sizes.

The docstring of the source follows, unchanged.


Uses the manuscript lane's SAGE_manuscript_completion_20260928/analyze_completed.py UNCHANGED (no bytecode written there), with three
of its module globals reassigned at run time, never in the file: RUNROOT to this asus/ folder, ARMS to fleet_baseline / fleet_price /
fleet_two_hour, and BASE_CONFIG to the NEW baseline's run_initialization.json effective parameters, so its declared-override check
compares each comparison arm with the new baseline. Its load_completed validates identity, configuration, digests, file presence,
retirement flags, component accounting and CSV/pickle agreement; its paired() checks the module-draw and environment digests and gives
SoH differences at common elapsed years among modules observed in both arms. Output goes only to asus/prod_scoring/.

PLAN.md predictions, in the plan's own wording:
  P-NEW2  cycling break-in remains inactive in the fleets: modules_with_breakin is 0 in all three arms (the reference was scored at
          calibration).
  P-NEW3  at a common elapsed year among identically paired observed modules, baseline SOH is at least price-rule SOH on average: from
          paired()['common_time_capacity'] at years 5, 10, 15, 20, 25, reported per year with the paired population; held when the mean
          (price minus baseline) is at most 0 at every year that has at least one paired module.
  P-NEW4  two-hour discharge has less cumulative cycling loss than the baseline at common observed ages: monthly_qcyc_history from both
          pickles at the same 730-hour bins (years 5, 10, 15, 20, 25), among modules observed in both arms at that age; held when the
          mean (two-hour minus baseline) is below 0 at every such age. The calendar direction is reported as exploratory, as the plan says.
P-NEW1 was scored at calibration (the reference retires at 15.49 years).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODES = HERE.parents[1]
AC_PATH = CODES / "SAGE_manuscript_completion_20260928" / "analyze_completed.py"
OUT = HERE / "scoring_6100"
RELEASE_NOTEBOOK = "433ee151d1ef1c3e3b802e6f7594f4e8100e3344f1d3f34d9db377591b41ec61"
OLD = CODES / "SAGE_production_25C_80_20260929" / "asus" / "prod_scoring"
OLD_BASELINE_MEAN_LIFE = 15.567444863013698  # value of registry row prod25_80_fleet_baseline_mean_service_life_years_20260929, copied from the registry at 18:43; checked against OLD/baseline_summary.json at run time. (The first version of this line held 15.566967123287672, typed from memory and wrong; the run-time check caught it at 18:42.)
ARMS = {"baseline": "fleet_baseline", "price": "fleet_price", "two_hour": "fleet_two_hour"}
YEARS = (5, 10, 15, 20, 25)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def monthly(arm: str):
    """Per-module monthly cumulative calendar and cycling loss and elapsed hours, in module order, from the arm's pickle."""
    with (HERE / ARMS[arm] / "sage_fleet_data.pkl").open("rb") as f:
        d = pickle.load(f)
    ids = [r["id"] for r in d["fleet_summaries"]]
    if ids != list(range(len(ids))):
        raise ValueError(f"{arm}: fleet_summaries not stored in module order; monthly histories cannot be aligned")
    elapsed = np.array([r["final_elapsed_hours"] for r in d["fleet_summaries"]], float)
    qcyc = np.asarray([m["monthly_qcyc_history"] for m in d["fleet_monthly_histories"]], float)
    qcal = np.asarray([m["monthly_qcal_history"] for m in d["fleet_monthly_histories"]], float)
    return elapsed, qcyc, qcal


def at_common_ages(a, b):
    """Mean of (b minus a) in cumulative cycling and calendar loss at the year boundaries both modules were observed to."""
    (ea, cya, caa), (eb, cyb, cab) = a, b
    rows = []
    for year in YEARS:
        h, j = year * 8760, year * 12 - 1
        ok = (ea >= h) & (eb >= h) & np.isfinite(cya[:, j]) & np.isfinite(cyb[:, j])
        dcy, dca = cyb[ok, j] - cya[ok, j], cab[ok, j] - caa[ok, j]
        rows.append({"year": year, "paired_observed_modules": int(ok.sum()),
                     "mean_cycling_loss_difference": float(dcy.mean()) if ok.any() else None,
                     "mean_calendar_loss_difference_exploratory": float(dca.mean()) if ok.any() else None})
    return rows


def paired_lifetimes(base, other) -> dict:
    """Asus addition, not in analyze_completed.py: per-module paired differences in service life and in revenue per service year.
    With retirement at 0.80 inside the horizon, final SoH is 0.80 for every retired module and says nothing; the life is the outcome.
    Pairing by module id, after analyze_completed.paired() has verified the module-draw and environment digests."""
    _, db, _, _ = base; _, do, _, _ = other
    if db.id.tolist() != do.id.tolist():
        raise ValueError("module ids differ between arms")
    lb, lo = db.lifespan_years.to_numpy(float), do.lifespan_years.to_numpy(float)
    rb, ro = db.revenue.to_numpy(float) / lb, do.revenue.to_numpy(float) / lo
    both_retired = (db.retired.to_numpy(bool)) & (do.retired.to_numpy(bool))
    q = lambda v: {p: float(np.percentile(v, p)) for p in (5, 25, 50, 75, 95)}
    dl, dr = lo - lb, ro - rb
    return {"paired_modules": int(len(dl)), "both_retired": int(both_retired.sum()),
            "life_years_other_minus_baseline": {"mean": float(dl.mean()), "quantiles": q(dl), "positive": int((dl > 0).sum()), "negative": int((dl < 0).sum()), "zero": int((dl == 0).sum())},
            "revenue_per_service_year_other_minus_baseline_usd": {"mean": float(dr.mean()), "quantiles": q(dr), "positive": int((dr > 0).sum()), "negative": int((dr < 0).sum())},
            "baseline_mean_revenue_per_service_year_usd": float(rb.mean()), "other_mean_revenue_per_service_year_usd": float(ro.mean()),
            "note": "censored modules (if any) enter at their 25-year observed duration; both_retired counts the pairs where neither is censored"}


def against_7055(arm: str, item) -> dict:
    """Per-module comparison with the 7,055 kWh production fleet of the same arm. Pairing is allowed only after the module-draw digest and
    the environment digest of the two runs are shown equal: the environment does not depend on installed energy and the module draws do
    not depend on it either (both verified here, not assumed). Differences are 6,100 kWh minus 7,055 kWh, per module, in service life,
    revenue over the life, revenue per service year and delivered energy."""
    import pandas as pd
    summary, df, _, _ = item
    old_summary = json.loads((OLD / f"{arm}_summary.json").read_text(encoding="utf-8"))
    same = {k: summary[k] == old_summary[k] for k in ("module_draws_sha256", "environment_sha256", "environment_hours")}
    out = {"digests_equal": same}
    if not all(same.values()):
        out["status"] = "NOT_PAIRED: digests differ"
        return out
    old = pd.read_csv(OLD / f"{arm}_module_summary.csv").sort_values("id").reset_index(drop=True)
    new = df.sort_values("id").reset_index(drop=True)
    if old.id.tolist() != new.id.tolist() or not np.array_equal(old.asset_seed.to_numpy(), new.asset_seed.to_numpy()):
        out["status"] = "NOT_PAIRED: ids or seeds differ"
        return out
    q = lambda v: {p: float(np.percentile(v, p)) for p in (5, 50, 95)}
    lo, ln = old.lifespan_years.to_numpy(float), new.lifespan_years.to_numpy(float)
    both = old.retired.to_numpy(bool) & new.retired.to_numpy(bool)
    dl = ln - lo
    dr = new.revenue.to_numpy(float) - old.revenue.to_numpy(float)
    dry = new.revenue.to_numpy(float) / ln - old.revenue.to_numpy(float) / lo
    de = new.grid_throughput_kwh.to_numpy(float) - old.grid_throughput_kwh.to_numpy(float)
    out.update(status="paired", modules=int(len(dl)), both_retired=int(both.sum()),
               life_years_6100_minus_7055={"mean": float(dl.mean()), "mean_where_both_retired": float(dl[both].mean()) if both.any() else None,
                                           "quantiles": q(dl), "negative": int((dl < 0).sum()), "positive": int((dl > 0).sum())},
               median_life_years={"6100": float(np.median(ln)), "7055": float(np.median(lo))},
               revenue_usd_6100_minus_7055={"mean": float(dr.mean()), "negative": int((dr < 0).sum()), "positive": int((dr > 0).sum())},
               revenue_per_service_year_usd_6100_minus_7055={"mean": float(dry.mean()), "negative": int((dry < 0).sum()), "positive": int((dry > 0).sum())},
               delivered_kwh_6100_minus_7055={"mean": float(de.mean())},
               note="undiscounted operating revenue net of charging cost over unequal lives; no capital cost enters, so the smaller battery's lower purchase cost is not counted")
    return out


def main() -> int:
    spec = importlib.util.spec_from_file_location("analyze_completed_manuscript_lane", AC_PATH)
    ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
    ac.RUNROOT = HERE
    ac.EXPECTED_NOTEBOOK = RELEASE_NOTEBOOK
    ac.ARMS = dict(ARMS)
    ac.BASE_CONFIG = json.loads((HERE / ARMS["baseline"] / "run_initialization.json").read_text(encoding="utf-8"))["effective_parameters"]
    OUT.mkdir(exist_ok=True)
    res = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": "STEVE_ASUS", "author": "Sage 24",
           "analyze_completed_sha256": sha(AC_PATH), "reassigned_globals": ["RUNROOT", "EXPECTED_NOTEBOOK", "ARMS", "BASE_CONFIG"], "arms": {}, "pairs": {}, "predictions": {}}
    loaded = {}
    for arm, folder in ARMS.items():
        try:
            item, state = ac.load_completed(arm, HERE / folder, OUT)
        except Exception as e:
            res["arms"][arm] = {"status": "VALIDATION_FAILED", "error": repr(e), "traceback": traceback.format_exc()}
            continue
        entry = {"status": state["status"]}
        if item is not None:
            summary, df, monthsoh, curves = item
            life = df.lifespan_years.to_numpy(float)
            entry.update(summary=summary, lifespan_years_quantiles={p: float(np.percentile(life, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
                         lifespan_years_mean=float(life.mean()), final_soh_min=float(df.final_soh.min()), final_soh_max=float(df.final_soh.max()))
            loaded[arm] = item
        else:
            entry.update(state)
        res["arms"][arm] = entry
    if "baseline" in loaded:
        for arm in ("price", "two_hour"):
            if arm in loaded:
                try:
                    res["pairs"][arm] = ac.paired(loaded["baseline"], loaded[arm])
                    res["pairs"][arm]["asus_paired_lifetimes"] = paired_lifetimes(loaded["baseline"], loaded[arm])
                except Exception as e:
                    res["pairs"][arm] = {"status": "PAIRING_FAILED", "error": repr(e)}
    if len(loaded) == 3:
        res["predictions"]["P-6100-2"] = {"statement": "break-in stays inactive in all 3,000 modules",
                                          "modules_with_breakin": {k: loaded[k][0]["modules_with_breakin"] for k in loaded},
                                          "held": all(x[0]["modules_with_breakin"] == 0 for x in loaded.values())}
        ct = res["pairs"].get("price", {}).get("common_time_capacity", [])
        scored = [r for r in ct if r["paired_observed_modules"] > 0]
        res["predictions"]["P-6100-3"] = {"statement": "at every common elapsed year, among paired modules in service in both arms, baseline state of health is at least the price-only arm's on average",
                                          "per_year_price_minus_baseline": ct,
                                          "held": bool(scored) and all(r["mean_soh_difference"] <= 0 for r in scored)}
        ages = at_common_ages(monthly("baseline"), monthly("two_hour"))
        scored4 = [r for r in ages if r["paired_observed_modules"] > 0]
        res["predictions"]["P-6100-4"] = {"statement": "at every common elapsed year the two-hour arm has less cumulative cycling loss than the baseline",
                                          "per_age_two_hour_minus_baseline": ages,
                                          "held": bool(scored4) and all(r["mean_cycling_loss_difference"] < 0 for r in scored4),
                                          "calendar_direction": "exploratory only, as PLAN.md states"}
        old_base = json.loads((OLD / "baseline_summary.json").read_text(encoding="utf-8"))
        assert abs(old_base["mean_observed_service_years"] - OLD_BASELINE_MEAN_LIFE) < 1e-9, "the stored 7,055 kWh baseline summary is not the registered one"
        b, p = loaded["baseline"][0], loaded["price"][0]
        res["predictions"]["P-6100-6"] = {"statement": "mean service life of the baseline fleet is shorter than the 15.567 years of the 7,055 kWh baseline fleet, and every baseline and price-only module retires inside the horizon",
                                          "baseline_mean_service_years": b["mean_observed_service_years"], "old_baseline_mean_service_years": old_base["mean_observed_service_years"],
                                          "retired": {"baseline": b["retired"], "price": p["retired"]},
                                          "held": b["mean_observed_service_years"] < old_base["mean_observed_service_years"] and b["retired"] == b["modules"] and p["retired"] == p["modules"]}
    res["against_7055_kwh"] = {}
    for arm, item in loaded.items():
        try:
            res["against_7055_kwh"][arm] = against_7055(arm, item)
        except Exception as e:
            res["against_7055_kwh"][arm] = {"status": "COMPARISON_FAILED", "error": repr(e)}
    path = OUT / f"scoring_6100_{time.strftime('%Y%m%d_%H%M')}.json"
    path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({arm: e["status"] for arm, e in res["arms"].items()}), "->", path.relative_to(HERE))
    for arm, e in res["arms"].items():
        if "summary" in e:
            s = e["summary"]
            print(f"{arm}: retired {s['retired']}, censored {s['right_censored']}, mean life {e['lifespan_years_mean']:.4f} y "
                  f"(median {e['lifespan_years_quantiles'][50]:.3f}), components {json.dumps(s['mean_terminal_component_loss'])}, "
                  f"revenue {s['mean_revenue_until_retirement_or_horizon_usd']:.2f}, breakin modules {s['modules_with_breakin']}")
        elif e["status"] == "VALIDATION_FAILED":
            print(f"{arm}: VALIDATION FAILED {e['error']}")
    for k, v in res["predictions"].items():
        print(k, "held" if v["held"] else "FAILED")
    for arm, v in res["against_7055_kwh"].items():
        print(arm, "against 7055 kWh:", json.dumps(v)[:700])
    return 0


if __name__ == "__main__":
    sys.exit(main())
