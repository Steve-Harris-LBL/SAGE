"""Run the frozen SAGE revision with explicit provenance and output semantics.

Full-horizon calibration and fleet calculations are restricted to STEVE_ASUS,
as requested by Steve. Use the separate short check scripts on DELL-17.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def verify_baseline(baseline: Path) -> None:
    """Refuse a changed bundle before starting any expensive calculation."""
    calibrated = baseline / "calibration.json"
    if calibrated.exists():
        report = json.loads(calibrated.read_text(encoding="utf8"))
        if not report["converged"]:
            raise ValueError("Calibration is not converged")
        expected = {"SAGE.ipynb":report["notebook_sha256"],
                    "sage_params.csv":report["calibrated_parameter_sha256"],
                    "parameter_provenance.csv":report["calibrated_provenance_sha256"],
                    "check_provenance.py":report["provenance_checker_sha256"]}
    else:
        expected = json.loads((baseline / "build_manifest.json").read_text(encoding="utf8"))["sha256"]
    for name, digest in expected.items():
        if hashlib.sha256((baseline/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baseline bundle changed: {name}")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_parameter(rows: list[dict[str, str]], name: str, value: Any, comment: str | None = None) -> None:
    row = next(r for r in rows if r["name"] == name)
    field = "value_str" if row["dtype"] == "str" else "value_float"
    row[field] = str(value)
    if comment is not None:
        row["comment"] = comment


def load_run(baseline: Path, output: Path, overrides: dict[str, Any], purpose: str) -> tuple[dict[str, Any], dict[str, Any]]:
    verify_baseline(baseline)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True)
    shutil.copy2(baseline / "SAGE.ipynb", output / "SAGE.ipynb")
    rows = read_rows(baseline / "sage_params.csv")
    for name, value in overrides.items():
        set_parameter(rows, name, value)
    write_rows(output / "sage_params.csv", rows)
    os.environ["SAGE_NOTEBOOK_FILE"] = str(output / "SAGE.ipynb")
    os.environ["SAGE_PARAMS_FILE"] = str(output / "sage_params.csv")
    os.environ["SAGE_PROVENANCE_FILE"] = str(baseline / "parameter_provenance.csv")
    os.environ["SAGE_PROVENANCE_PARAMS_FILE"] = str(baseline / "sage_params.csv")
    notebook = json.loads((output / "SAGE.ipynb").read_text(encoding="utf8"))
    ns: dict[str, Any] = {"__name__": "__main__", "SAGE_RUN_PURPOSE": purpose}
    for index in [0, 1, 2, 3, 5, 6]:
        exec(compile("".join(notebook["cells"][index]["source"]), f"SAGE cell {index}", "exec"), ns)
    info = ns["model_metadata"](ns["sage_params"])
    info.update(machine=platform.node(), purpose=purpose, baseline_directory=str(baseline))
    (output / "run_initialization.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return ns, notebook


def calibrate(baseline: Path, output: Path, tolerance: float, max_iterations: int) -> None:
    ns, _ = load_run(baseline, output, {}, "calibration")
    sp = ns["sage_params"]
    if sp.charge_scheduler != "degradation_aware" or sp.num_discharge_hours != 4:
        raise ValueError("The baseline calibration is for the declared four-hour degradation-aware case")
    environment = ns["generate_sage_environment"](sp.simulation_years * ns["HOURS_PER_YEAR"], sp, seed=sp.random_seed, verbose=False)
    history: list[dict[str, Any]] = []
    price = sp.degradation_price_usd_per_unit_fade
    report: dict[str, Any] = {"converged": False, "relative_tolerance": tolerance,
                            "max_iterations": max_iterations, "iterations": history}
    for index in range(max_iterations):
        started = time.perf_counter()
        cfg = replace(sp, degradation_price_usd_per_unit_fade=price)
        initial = ns["make_initial_state"](cfg)
        law = ns["GasperLongTerm"].from_params(asdict(cfg))
        commands, audit = ns["build_shared_schedule"](environment, cfg, law, initial)
        states, final, detail = ns["sage_simulate_trajectory"](initial, environment, commands, cfg,
            gradient_factor=0.5, quality_factor=1.0)
        if final.soh_true > cfg.SoH_EOL:
            raise RuntimeError("Calibration reference is horizon-censored; no lifetime fixed point can be claimed")
        revenue = sum(e.p_market * (pd - pc) / 1000 for e, pd, pc in zip(environment,
            detail["P_grid_dis_realized_kw"], detail["P_grid_ch_realized_kw"]))
        fade = final.q_loss_cal + final.q_loss_cyc
        updated = revenue / fade
        if updated <= 0:
            raise RuntimeError("Nonpositive revenue/fade calibration; review the economics instead of clipping the price")
        residual = abs(updated - price) / max(abs(price), abs(updated))
        row = {"iteration": index+1, "input_price": price, "revenue_over_fade": updated,
               "relative_residual": residual, "revenue_usd": revenue, "capacity_fade": fade,
               "elapsed_simulated_hours": len(states), "wall_seconds": time.perf_counter()-started,
               "effective_parameters": asdict(cfg)}
        history.append(row)
        report["converged"] = residual <= tolerance
        (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        (output / f"iteration_{index+1:02d}_schedule.json").write_text(json.dumps(audit), encoding="utf8")
        print(json.dumps({k:v for k,v in row.items() if k!="effective_parameters"}), flush=True)
        if report["converged"]:
            # Save the input price whose fixed-point residual was actually measured.
            calibrated = output / "calibrated_baseline"
            calibrated.mkdir()
            for name in ["SAGE.ipynb", "check_provenance.py"]:
                shutil.copy2(baseline / name, calibrated / name)
            rows = read_rows(baseline / "sage_params.csv")
            set_parameter(rows, "degradation_price_usd_per_unit_fade", price,
                          f"Fixed point on this notebook and shared reference; measured relative residual {residual:.12g}. Trace: {output / 'calibration.json'}")
            write_rows(calibrated / "sage_params.csv", rows)
            prov = read_rows(baseline / "parameter_provenance.csv")
            record = next(r for r in prov if r["parameter"]=="degradation_price_usd_per_unit_fade")
            record.update(value=str(price), source=str(output / "calibration.json"),
                          rationale="Lifetime net revenue divided by measured capacity fade, self-consistent under the shared age-aware degradation-aware controller",
                          notes=f"Calibrated on {platform.node()}; input price retained because its fixed-point residual {residual:.12g} meets {tolerance:.12g}.")
            write_rows(calibrated / "parameter_provenance.csv", prov)
            report["calibrated_parameter_sha256"] = hashlib.sha256((calibrated / "sage_params.csv").read_bytes()).hexdigest()
            report["notebook_sha256"] = hashlib.sha256((calibrated / "SAGE.ipynb").read_bytes()).hexdigest()
            report["calibrated_provenance_sha256"] = hashlib.sha256((calibrated / "parameter_provenance.csv").read_bytes()).hexdigest()
            report["provenance_checker_sha256"] = hashlib.sha256((calibrated / "check_provenance.py").read_bytes()).hexdigest()
            (calibrated / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            return
        price = updated
    raise RuntimeError("Fixed-point calibration did not converge; all iterates are retained. Do not launch final fleets.")


def fleet(baseline: Path, output: Path, scenario: str, fleet_size: int | None, pilot: bool) -> None:
    if not pilot:
        report = json.loads((baseline / "calibration.json").read_text(encoding="utf8"))
        if not report["converged"]:
            raise ValueError("Final fleets require a converged saved baseline calibration")
        if report["calibrated_parameter_sha256"] != hashlib.sha256((baseline / "sage_params.csv").read_bytes()).hexdigest():
            raise ValueError("Calibrated parameter file changed")
        if report["notebook_sha256"] != hashlib.sha256((baseline / "SAGE.ipynb").read_bytes()).hexdigest():
            raise ValueError("Calibration belongs to a different notebook")
    overrides: dict[str, Any] = {}
    if scenario == "price":
        overrides["charge_scheduler"] = "price"
    elif scenario == "two_hour":
        overrides["num_discharge_hours"] = 2
    if fleet_size is not None:
        if fleet_size <= 0:
            raise ValueError("fleet_size must be positive")
        overrides.update(fleet_size=fleet_size, hourly_records_kept=fleet_size)
    ns, notebook = load_run(baseline, output, overrides, "pilot" if pilot else "production")
    timings: dict[str, float] = {}
    for index in [8, 10, 11, 13, 14]:
        start = time.perf_counter()
        exec(compile("".join(notebook["cells"][index]["source"]), f"SAGE cell {index}", "exec"), ns)
        timings[str(index)] = time.perf_counter()-start
        (output / "timing.json").write_text(json.dumps(timings, indent=2), encoding="utf8")
    ns["audit_df"].to_csv(output / "shared_schedule_audit.csv", index=False)
    summary = {"purpose":"pilot" if pilot else "production", "scenario":scenario,
               "machine":platform.node(), "fleet_size":len(ns["fleet_summaries"]),
               "output_schema":ns["SAGE_OUTPUT_SCHEMA"], "cell_seconds":timings,
               "metadata":ns["model_metadata"](ns["sage_params"])}
    (output / "completion.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=["calibrate","pilot","fleet"])
    parser.add_argument("--baseline-dir",type=Path,default=HERE/"release")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--scenario",choices=["baseline","price","two_hour"],default="baseline")
    parser.add_argument("--fleet-size",type=int)
    parser.add_argument("--tolerance",type=float,default=1e-4)
    parser.add_argument("--max-iterations",type=int,default=20)
    args=parser.parse_args()
    if platform.node().upper() != "STEVE_ASUS":
        raise RuntimeError("Full-horizon calculations are assigned to STEVE_ASUS. Use the short verification scripts on DELL-17.")
    if not 0 < args.tolerance < 1 or args.max_iterations < 1:
        raise ValueError("Invalid calibration stopping criteria")
    if args.mode=="calibrate":
        calibrate(args.baseline_dir.resolve(),args.out.resolve(),args.tolerance,args.max_iterations)
    else:
        if args.mode=="pilot" and args.fleet_size is None:
            raise ValueError("Specify --fleet-size for a timing pilot")
        fleet(args.baseline_dir.resolve(),args.out.resolve(),args.scenario,args.fleet_size,args.mode=="pilot")


if __name__=="__main__":
    main()
