"""Degradation-price calibration (option 2) whose search continues by bisection when the plain fixed-point iteration cycles.

PLAN_AMENDMENT_1.md states the rule and why it was needed. The evaluation of one price is calibrate_horizon.calibrate_horizon's,
line for line: run_revision.load_run, the environment, the shared schedule, sage_simulate_trajectory at gradient 0.5 and quality 1,
the revenue sum on realized powers, fade = q_loss_cal + q_loss_cyc, the residual divided by the larger price, the saved iterates
and schedules, and the calibrated_baseline folder with the input price whose residual was measured. Only the choice of the NEXT
price differs, and only after a cycle:

  fixed_point   next price = revenue over fade (as before), until an iterate returns exactly an earlier iterate's revenue over fade
  bisection     next price = midpoint of the bracket formed by the last two input prices of the cycle, moved by the sign of the
                midpoint's residual

On a calibration that never cycles this driver takes the same steps as calibrate_horizon.py and returns the same price.
"""
from __future__ import annotations
import hashlib, json, platform, shutil, sys, time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_revision as rr
import calibrate_horizon as ch

SOLVER = ("plain fixed-point iteration, next price = revenue over fade; if an iterate returns exactly the revenue over fade of an earlier iterate the iteration has "
          "entered a cycle, and the search continues by bisection between the last two input prices, whose signed residuals are of opposite sign; the first input "
          "price whose relative residual meets the tolerance is accepted")


def calibrate_bracketed(baseline: Path, output: Path, tolerance: float, max_evaluations: int, rec, ruling: str) -> None:
    ns, _ = rr.load_run(baseline, output, {}, "calibration_option2_bracketed")
    rec.install(ns)
    sp = ns["sage_params"]
    if sp.charge_scheduler != "degradation_aware" or sp.num_discharge_hours != 4:
        raise ValueError("The baseline calibration is for the declared four-hour degradation-aware case")
    environment = ns["generate_sage_environment"](sp.simulation_years * ns["HOURS_PER_YEAR"], sp, seed=sp.random_seed, verbose=False)
    history: list[dict[str, Any]] = []
    price = sp.degradation_price_usd_per_unit_fade
    report: dict[str, Any] = {"converged": False, "relative_tolerance": tolerance, "max_iterations": max_evaluations, "iterations": history,
                              "definition": ch.DEFINITION, "ruling": ruling, "solver": SOLVER, "horizon_years": int(sp.simulation_years), "SoH_EOL": float(sp.SoH_EOL)}
    step = "fixed_point"
    low: float | None = None
    high: float | None = None
    for index in range(max_evaluations):
        started = time.perf_counter()
        cfg = replace(sp, degradation_price_usd_per_unit_fade=price)
        initial = ns["make_initial_state"](cfg)
        law = ns["GasperLongTerm"].from_params(asdict(cfg))
        commands, audit = ns["build_shared_schedule"](environment, cfg, law, initial)
        states, final, detail = ns["sage_simulate_trajectory"](initial, environment, commands, cfg, gradient_factor=0.5, quality_factor=1.0)
        censored = bool(final.soh_true > cfg.SoH_EOL)
        revenue = sum(e.p_market * (pd - pc) / 1000 for e, pd, pc in zip(environment, detail["P_grid_dis_realized_kw"], detail["P_grid_ch_realized_kw"]))
        fade = final.q_loss_cal + final.q_loss_cyc
        updated = revenue / fade
        if updated <= 0:
            raise RuntimeError("Nonpositive revenue/fade calibration; review the economics instead of clipping the price")
        residual = abs(updated - price) / max(abs(price), abs(updated))
        row = {"iteration": index + 1, "input_price": price, "revenue_over_fade": updated, "relative_residual": residual, "revenue_usd": revenue, "capacity_fade": fade,
               "calendar_fade": final.q_loss_cal, "cycling_fade": final.q_loss_cyc, "breakin_fade": getattr(final, "q_loss_cyc_breakin", None), "final_soh": final.soh_true,
               "reference_right_censored": censored, "elapsed_simulated_hours": len(states), "wall_seconds": time.perf_counter() - started,
               "solver_step": step, "signed_residual": updated - price, "bracket": [low, high] if low is not None else None, "effective_parameters": asdict(cfg)}
        history.append(row)
        report["converged"] = residual <= tolerance
        (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        (output / f"iteration_{index + 1:02d}_schedule.json").write_text(json.dumps(audit), encoding="utf8")
        rec.write(output / "hold_incidence.json")
        print(json.dumps({k: v for k, v in row.items() if k != "effective_parameters"}), flush=True)
        if report["converged"]:
            calibrated = output / "calibrated_baseline"
            calibrated.mkdir()
            for name in ["SAGE.ipynb", "check_provenance.py"]:
                shutil.copy2(baseline / name, calibrated / name)
            rows = rr.read_rows(baseline / "sage_params.csv")
            rr.set_parameter(rows, "degradation_price_usd_per_unit_fade", price,
                             f"Calibrated under option 2 ({ch.DEFINITION}); reached by {step}; reference right-censored {censored}; measured relative residual {residual:.12g} "
                             f"against tolerance {tolerance:.12g}. Trace: {output / 'calibration.json'}")
            rr.write_rows(calibrated / "sage_params.csv", rows)
            prov = rr.read_rows(baseline / "parameter_provenance.csv")
            record = next(r for r in prov if r["parameter"] == "degradation_price_usd_per_unit_fade")
            record.update(value=str(price), source=str(output / "calibration.json"),
                          rationale=("Net revenue over the reference's simulated life divided by its capacity fade at the end of that life (to retirement, or to the declared horizon when the reference is "
                                     "right-censored; Steve's option-2 ruling of 2026-09-28), self-consistent within the stated tolerance under the shared age-aware degradation-aware controller"),
                          notes=(f"Calibrated on {platform.node()}; input price retained because its residual {residual:.12g} meets {tolerance:.12g}; reached by {step} "
                                 f"({'the plain iteration cycled; see PLAN_AMENDMENT_1.md' if step == 'bisection' else 'no cycle occurred'}); reference right-censored {censored}."))
            rr.write_rows(calibrated / "parameter_provenance.csv", prov)
            report["calibrated_parameter_sha256"] = hashlib.sha256((calibrated / "sage_params.csv").read_bytes()).hexdigest()
            report["notebook_sha256"] = hashlib.sha256((calibrated / "SAGE.ipynb").read_bytes()).hexdigest()
            report["calibrated_provenance_sha256"] = hashlib.sha256((calibrated / "parameter_provenance.csv").read_bytes()).hexdigest()
            report["provenance_checker_sha256"] = hashlib.sha256((calibrated / "check_provenance.py").read_bytes()).hexdigest()
            report["accepted_by"] = step
            (calibrated / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            return
        if low is None:
            if any(r["revenue_over_fade"] == updated for r in history[:-1]):
                a, b = history[-2], history[-1]
                lo, hi = (a, b) if a["input_price"] < b["input_price"] else (b, a)
                if not (lo["signed_residual"] > 0 > hi["signed_residual"]):
                    raise RuntimeError("The iteration cycles without a bracketing sign change; all iterates are retained. Review before any fleet.")
                low, high = lo["input_price"], hi["input_price"]
                price, step = (low + high) / 2.0, "bisection"
            else:
                price, step = updated, "fixed_point"
        else:
            if updated - price > 0:
                low = price
            else:
                high = price
            price, step = (low + high) / 2.0, "bisection"
    raise RuntimeError("Calibration did not meet its tolerance within the evaluation cap; all iterates are retained. Do not launch final fleets.")
