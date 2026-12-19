"""Degradation-price calibration of the complete-Gasper SAGE code under Steve's ruling of 2026-09-28 ("use option 2 and rerun the
calibration", on the Asus), after the preflight found the reference right-censored at the 25-year horizon.

OPTION 2: the price is the fixed point of (net revenue of the quality-one mean-rack reference over its simulated life) / (capacity fade
at the end of that life), where the simulated life ends at retirement (SoH <= SoH_EOL) or, if the reference is still in service, at the
declared horizon (simulation_years). When the reference retires inside the horizon this is exactly Dell's run_revision.calibrate; the
ONLY change is that a horizon-censored reference is accepted and recorded instead of refused. Everything else is Dell's code path,
unchanged and imported from run_revision.py (hash d44d610b..., verified in hash_check.json): load_run, the environment, the shared
schedule, sage_simulate_trajectory at gradient 0.5 and quality 1, the revenue sum on realized powers, fade = q_loss_cal + q_loss_cyc,
the relative residual, tolerance and iteration cap, the saved iterates and schedules, the calibrated_baseline folder with the input
price whose residual was measured, and the calibration.json fields that run_revision's verify_baseline and fleet mode read. The
observe-only calendar-hold recorder (hold_recorder.py) is installed as in the preflight.

Usage (from this folder, PYTHONUTF8=1): python -u calibrate_horizon.py --out calibration_20260928_horizon_tol3e-4
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, shutil, sys, time, traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_revision as rr
from hold_recorder import HoldRecorder

RULING = "Steve, 2026-09-28 13:5x on the Asus: 'use option 2 and rerun the calibration' (price defined over the simulated horizon when the reference is right-censored)"
DEFINITION = ("net revenue of the quality-one mean-rack reference over its simulated life divided by its capacity fade at the end of that life; the life ends at retirement "
              "(SoH <= SoH_EOL) or at the declared horizon if the reference is still in service (right-censored)")


def calibrate_horizon(baseline: Path, output: Path, tolerance: float, max_iterations: int, rec: HoldRecorder) -> None:
    ns, _ = rr.load_run(baseline, output, {}, "calibration_option2_horizon")
    rec.install(ns)
    sp = ns["sage_params"]
    if sp.charge_scheduler != "degradation_aware" or sp.num_discharge_hours != 4:
        raise ValueError("The baseline calibration is for the declared four-hour degradation-aware case")
    environment = ns["generate_sage_environment"](sp.simulation_years * ns["HOURS_PER_YEAR"], sp, seed=sp.random_seed, verbose=False)
    history: list[dict[str, Any]] = []
    price = sp.degradation_price_usd_per_unit_fade
    report: dict[str, Any] = {"converged": False, "relative_tolerance": tolerance, "max_iterations": max_iterations, "iterations": history,
                              "definition": DEFINITION, "ruling": RULING, "horizon_years": int(sp.simulation_years), "SoH_EOL": float(sp.SoH_EOL)}
    for index in range(max_iterations):
        started = time.perf_counter()
        cfg = replace(sp, degradation_price_usd_per_unit_fade=price)
        initial = ns["make_initial_state"](cfg)
        law = ns["GasperLongTerm"].from_params(asdict(cfg))
        commands, audit = ns["build_shared_schedule"](environment, cfg, law, initial)
        states, final, detail = ns["sage_simulate_trajectory"](initial, environment, commands, cfg, gradient_factor=0.5, quality_factor=1.0)
        censored = bool(final.soh_true > cfg.SoH_EOL)          # recorded, not refused: the ONLY change from run_revision.calibrate
        revenue = sum(e.p_market * (pd - pc) / 1000 for e, pd, pc in zip(environment, detail["P_grid_dis_realized_kw"], detail["P_grid_ch_realized_kw"]))
        fade = final.q_loss_cal + final.q_loss_cyc
        updated = revenue / fade
        if updated <= 0:
            raise RuntimeError("Nonpositive revenue/fade calibration; review the economics instead of clipping the price")
        residual = abs(updated - price) / max(abs(price), abs(updated))
        row = {"iteration": index + 1, "input_price": price, "revenue_over_fade": updated, "relative_residual": residual, "revenue_usd": revenue, "capacity_fade": fade,
               "calendar_fade": final.q_loss_cal, "cycling_fade": final.q_loss_cyc, "breakin_fade": getattr(final, "q_loss_cyc_breakin", None), "final_soh": final.soh_true,
               "reference_right_censored": censored, "elapsed_simulated_hours": len(states), "wall_seconds": time.perf_counter() - started, "effective_parameters": asdict(cfg)}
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
                             f"Fixed point on this notebook and shared reference under option 2 ({DEFINITION}); reference right-censored {censored}; measured relative residual {residual:.12g}. Trace: {output / 'calibration.json'}")
            rr.write_rows(calibrated / "sage_params.csv", rows)
            prov = rr.read_rows(baseline / "parameter_provenance.csv")
            record = next(r for r in prov if r["parameter"] == "degradation_price_usd_per_unit_fade")
            record.update(value=str(price), source=str(output / "calibration.json"),
                          rationale=("Net revenue over the reference's simulated life divided by its capacity fade at the end of that life (to retirement, or to the declared horizon when the reference is "
                                     "right-censored; Steve's option-2 ruling of 2026-09-28), self-consistent under the shared age-aware degradation-aware controller"),
                          notes=f"Calibrated on {platform.node()}; input price retained because its fixed-point residual {residual:.12g} meets {tolerance:.12g}; reference right-censored {censored}.")
            rr.write_rows(calibrated / "parameter_provenance.csv", prov)
            report["calibrated_parameter_sha256"] = hashlib.sha256((calibrated / "sage_params.csv").read_bytes()).hexdigest()
            report["notebook_sha256"] = hashlib.sha256((calibrated / "SAGE.ipynb").read_bytes()).hexdigest()
            report["calibrated_provenance_sha256"] = hashlib.sha256((calibrated / "parameter_provenance.csv").read_bytes()).hexdigest()
            report["provenance_checker_sha256"] = hashlib.sha256((calibrated / "check_provenance.py").read_bytes()).hexdigest()
            (calibrated / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            return
        price = updated
    raise RuntimeError("Fixed-point calibration did not converge; all iterates are retained. Do not launch final fleets.")


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tolerance", type=float, default=0.0003); ap.add_argument("--max-iterations", type=int, default=20)
    a = ap.parse_args()
    if platform.node().upper() != "STEVE_ASUS":
        raise RuntimeError("Full-horizon calculations are assigned to STEVE_ASUS")
    out = (HERE / a.out).resolve(); rec = HoldRecorder()
    launch = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "machine": platform.node(), "python": sys.version.split()[0], "baseline_dir": str(HERE / "release"), "out": str(out),
              "tolerance": a.tolerance, "max_iterations": a.max_iterations, "definition": DEFINITION, "ruling": RULING, "PYTHONUTF8": os.environ.get("PYTHONUTF8")}
    (HERE / f"{a.out}_launch.json").write_text(json.dumps(launch, indent=1), encoding="utf-8")
    print(json.dumps({"launch": {k: launch[k] for k in ("started", "pid", "machine", "out")}}), flush=True)
    t0 = time.time()
    try:
        calibrate_horizon((HERE / "release").resolve(), out, a.tolerance, a.max_iterations, rec)
    except Exception:
        traceback.print_exc(); raise
    finally:
        if out.exists():
            rep = rec.report(); rep.update({"wall_seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            (out / "hold_incidence.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
