"""Prelaunch verification of the 6,100 kWh / total-loss-charge release (PLAN.md), on STEVE_ASUS.

Bounded: the parent notebook (d3f910ef) and the release notebook are loaded side by side in one process and run on single days,
on a 60-day integration and on aged states. Every comparison between the two uses identical parameter values and identical states.
The two checks that walk 25 years are separate: the reproduction of the stored 7,055 kWh schedules (control_reproduce_7055.py) and
the selected-candidate measurement, which the calibration itself records on every day of every iterate (objective_recorder.py).

The list follows FROM-DELL17-799's required prelaunch checks, named B1 to B6 below, with the build checks (A), the side-by-side
comparison with the parent code (C) and the provenance gate (F).

Writes verification/VERIFICATION.json. Exit code 0 only if every check is true.
Run from Codes:  _env/dv/Scripts/python.exe SAGE_production_6100kWh_total_loss_20260929/verify_release.py
"""
from __future__ import annotations
import contextlib, hashlib, importlib.util, io, json, math, os, platform, sys, time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "SAGE_production_25C_80_20260929" / "asus" / "calibration" / "calibrated_baseline"
RELEASE = HERE / "release"
OUT = HERE / "verification"
DAY_INDEX = [1, 45, 100, 190, 250, 330]
LOADED = [0, 1, 2, 3, 5, 6]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(bundle: Path, purpose: str) -> tuple[dict[str, Any], dict[str, Any]]:
    os.environ["SAGE_PARAMS_FILE"] = str(bundle / "sage_params.csv")
    os.environ["SAGE_NOTEBOOK_FILE"] = str(bundle / "SAGE.ipynb")
    os.environ["SAGE_PROVENANCE_FILE"] = str(bundle / "parameter_provenance.csv")
    os.environ["SAGE_PROVENANCE_PARAMS_FILE"] = str(bundle / "sage_params.csv")
    notebook = json.loads((bundle / "SAGE.ipynb").read_text(encoding="utf8"))
    ns: dict[str, Any] = {"__name__": "__main__", "SAGE_RUN_PURPOSE": purpose}
    with contextlib.redirect_stdout(io.StringIO()):
        for index in LOADED:
            exec(compile("".join(notebook["cells"][index]["source"]), f"SAGE cell {index}", "exec"), ns)
    return ns, notebook


def as_actual(ns: dict, day: list) -> list:
    """The day as the scheduler forecasts it, presented as the realized day."""
    return [replace(e, p_market=e.p_forecast, T_ambient=e.T_amb_forecast, T_outdoor=e.T_outdoor_forecast, is_valid=True) for e in day]


def state_in(ns: dict, fields: dict) -> Any:
    return ns["SAGEState"](**fields)


def main() -> int:
    if platform.node().upper() != "STEVE_ASUS":
        raise RuntimeError("Prelaunch verification of this release runs on STEVE_ASUS")
    t0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    checks: dict[str, bool] = {}
    measured: dict[str, Any] = {}
    notes: dict[str, str] = {}

    # ------------------------------------------------------------------ A. build
    manifest = json.loads((RELEASE / "build_manifest.json").read_text(encoding="utf8"))
    checks["A1_parent_bundle_is_the_adopted_calibrated_bundle"] = (
        all(sha(PARENT / k) == v for k, v in manifest["parent_sha256"].items())
        and manifest["parent_sha256"]["SAGE.ipynb"].startswith("d3f910ef813c014b") and manifest["parent_sha256"]["sage_params.csv"].startswith("f2de5978fc5b1ccd"))
    checks["A2_release_files_equal_their_manifest"] = all(sha(RELEASE / k) == v for k, v in manifest["sha256"].items())
    old_nb = json.loads((PARENT / "SAGE.ipynb").read_text(encoding="utf8"))
    new_nb = json.loads((RELEASE / "SAGE.ipynb").read_text(encoding="utf8"))
    differing = [i for i, (a, b) in enumerate(zip(old_nb["cells"], new_nb["cells"])) if a != b]
    old6, new6 = "".join(old_nb["cells"][6]["source"]).splitlines(), "".join(new_nb["cells"][6]["source"]).splitlines()
    import difflib
    ops = [op for op in difflib.SequenceMatcher(None, old6, new6, autojunk=False).get_opcodes() if op[0] != "equal"]
    removed = [l for tag, i1, i2, j1, j2 in ops for l in old6[i1:i2]]
    added = [l for tag, i1, i2, j1, j2 in ops for l in new6[j1:j2]]
    measured["notebook_diff"] = {"cells_that_differ": differing, "lines_removed": len(removed), "lines_added": len(added), "removed": removed, "added": added}
    checks["A3_only_cell_6_differs_and_cell_count_is_equal"] = differing == [6] and len(old_nb["cells"]) == len(new_nb["cells"]) and {k: v for k, v in old_nb.items() if k != "cells"} == {k: v for k, v in new_nb.items() if k != "cells"}
    intended_tokens = ["calendar_fade", "cycle_fade", "'cycle_loss'", "'total_loss'", "cycle_loss_forecast", "total_loss_forecast", "scheduler_degradation_charge", "# Steve, 2026-09-29", "# calendar plus cycling", "# its charging cost", "Candidate predicted loss must be finite"]
    checks["A4_every_added_line_carries_an_intended_token"] = all(any(t in l for t in intended_tokens) for l in added) and len(removed) == 3 and len(added) == 11
    checks["A5_removed_lines_are_the_three_intended"] = (any("fade = final.q_loss_cal - state.q_loss_cal" in l for l in removed) and any("candidates.append" in l for l in removed) and any("audit.append" in l for l in removed))

    # ------------------------------------------------------------------ load both notebooks
    OLD, _ = load(PARENT, "bounded_verification_parent_code")
    NEW, _ = load(RELEASE, "bounded_verification_release")
    sp_new = NEW["sage_params"]
    sp_old = OLD["sage_params"]
    checks["A6_release_parameters_equal_parent_except_capacity"] = (asdict(replace(sp_new, capacity_kwh=7055.0)) == asdict(sp_old) and sp_new.capacity_kwh == 6100.0 and sp_old.capacity_kwh == 7055.0)
    checks["A7_configuration_retained_25C_80_percent_25_years"] = (sp_new.container_baseline == 25.0 and sp_new.SoH_EOL == 0.8 and sp_new.simulation_years == 25 and sp_new.fleet_size == 1000
        and sp_new.random_seed == sp_old.random_seed and sp_new.fleet_seed == sp_old.fleet_seed and sp_new.calendar_model == sp_new.cycle_model == "gasper2022")
    spec = importlib.util.spec_from_file_location("_gate", RELEASE / "check_provenance.py")
    gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)
    with contextlib.redirect_stdout(io.StringIO()):
        checks["F1_provenance_gate_passes_on_the_release"] = bool(gate.check_provenance(params_csv=str(RELEASE / "sage_params.csv"), provenance_csv=str(RELEASE / "parameter_provenance.csv")))

    hours = sp_new.simulation_years * NEW["HOURS_PER_YEAR"]
    env_new = NEW["generate_sage_environment"](hours, sp_new, seed=sp_new.random_seed, verbose=False)
    env_old = OLD["generate_sage_environment"](hours, sp_old, seed=sp_old.random_seed, verbose=False)
    fields = ["t_timestamp", "p_market", "p_forecast", "T_ambient", "T_amb_forecast", "T_outdoor", "T_outdoor_forecast", "is_valid"]
    checks["C0_environment_identical_under_both_notebooks_and_both_sizes"] = len(env_new) == len(env_old) == hours and all(all(getattr(a, k) == getattr(b, k) for k in fields) for a, b in zip(env_new, env_old))

    law_new = NEW["GasperLongTerm"].from_params(asdict(sp_new))
    price = float(sp_new.degradation_price_usd_per_unit_fade)

    # ------------------------------------------------------------------ genuine states from a 60-day integration of the release
    n60 = 60 * 24
    initial = NEW["make_initial_state"](sp_new)
    cmd60, audit60 = NEW["build_shared_schedule"](env_new[:n60], sp_new, law_new, initial)
    traj60, final60, detail60 = NEW["sage_simulate_trajectory"](initial, env_new[:n60], cmd60, sp_new, gradient_factor=0.5, quality_factor=1.0)
    checks["B0_sixty_day_integration_complete_and_components_sum"] = (len(traj60) == n60 and all(math.isclose(1 - s.soh_true, s.q_loss_cal + s.q_loss_cyc, abs_tol=1e-14) for s in traj60)
        and all(s.q_loss_cyc_breakin == 0 for s in traj60))
    checks["B0_reference_and_actual_agree_over_sixty_days"] = all(math.isclose(traj60[24 * (i + 1) - 1].q_loss_cal, r["reference_qcal"], abs_tol=1e-14) and math.isclose(traj60[24 * (i + 1) - 1].q_loss_cyc, r["reference_qcyc"], abs_tol=1e-14) for i, r in enumerate(audit60))
    checks["B0_audit_forecast_components_sum"] = all(r["total_loss_forecast"] == r["calendar_loss_forecast"] + r["cycle_loss_forecast"] for r in audit60)
    boundary = asdict(traj60[24 * 30 - 1])          # a genuine state at a day boundary
    boundary["t_index"] = 0
    states = {
        "fresh": asdict(initial),
        "day30_genuine": dict(boundary),
        "aged_soh_0p90": dict(boundary, soh_true=0.90, q_loss_cal=0.08, q_loss_cyc=0.02, q_loss_cyc_breakin=0.0, t_cal_cumulative=8 * 8760.0, fec_stress_cumulative=2000.0),
        "aged_with_breakin": dict(boundary, soh_true=0.90, q_loss_cal=0.08, q_loss_cyc=0.02, q_loss_cyc_breakin=0.001, t_cal_cumulative=8 * 8760.0, fec_stress_cumulative=2000.0),
        "near_retirement_soh_0p8004": dict(boundary, soh_true=0.8004, q_loss_cal=0.1680, q_loss_cyc=0.0316, q_loss_cyc_breakin=0.0, t_cal_cumulative=14 * 8760.0, fec_stress_cumulative=3600.0),
        "planning_reference_past_retirement": dict(boundary, soh_true=0.8, q_loss_cal=0.17, q_loss_cyc=0.04, q_loss_cyc_breakin=0.0, t_cal_cumulative=17 * 8760.0, fec_stress_cumulative=4400.0),
    }
    in_service = {"fresh", "day30_genuine", "aged_soh_0p90", "aged_with_breakin", "near_retirement_soh_0p8004"}

    def day(env: list, k: int) -> list:
        return env[24 * k:24 * (k + 1)]

    # ------------------------------------------------------------------ B1 to B3: what each candidate is charged
    E, C = NEW["SAGEEnvironmentStep"], NEW["SAGECommand"]
    n_candidates = 0
    worst = {"calendar": 0.0, "cycle": 0.0, "total": 0.0, "cost": 0.0, "objective": 0.0, "components": 0.0, "executed_calendar": 0.0, "executed_cycle": 0.0, "executed_soh": 0.0}
    b1 = b2 = b3 = input_preserved = True
    executed_days = skipped_executed = 0
    min_cal = min_cyc = float("inf")
    selection_differs_bounded = 0
    spread_usd_max = 0.0
    for name, f in states.items():
        for k in DAY_INDEX:
            state = state_in(NEW, f)
            before = asdict(state)
            d = day(env_new, k)
            commands, rows = NEW["select_shared_day"](state, d, sp_new, law_new)
            input_preserved &= asdict(state) == before
            forecast = [E(e.t_timestamp, e.p_forecast, e.p_forecast, e.T_amb_forecast, e.T_amb_forecast, e.T_outdoor_forecast, e.T_outdoor_forecast, True) for e in d]
            dur = int(sp_new.num_discharge_hours)
            for r in rows:
                n_candidates += 1
                c, s = r["charge_start"], r["discharge_start"]
                own = [C(sp_new.P_dis if s <= h < s + dur else -sp_new.P_ch if c <= h < s else 0.0) for h in range(24)]
                traj, final, diag = NEW["_sage_run_cycle_day"](state, forecast, own, sp_new, law_new, 0.5, 1.0, planning=True)
                cal = final.q_loss_cal - state.q_loss_cal
                cyc = final.q_loss_cyc - state.q_loss_cyc
                # The notebook sums numpy floats, which Python adds plainly; a sum over Python floats is compensated since 3.12 and
                # differs in the last digits (2.8e-14 USD here on the first run of this script). The check repeats the notebook's arithmetic.
                cost = sum((p * q / 1000 for p, q in zip(np.array([e.p_forecast for e in forecast]), diag["P_grid_ch_realized_kw"])))
                long_inc = diag["cycle_day"]["long_term_cycle_loss"] - (state.q_loss_cyc - state.q_loss_cyc_breakin)
                brk_inc = diag["cycle_day"]["breakin_cycle_loss"] - state.q_loss_cyc_breakin
                worst["calendar"] = max(worst["calendar"], abs(r["calendar_loss"] - cal))
                worst["cycle"] = max(worst["cycle"], abs(r["cycle_loss"] - cyc))
                worst["total"] = max(worst["total"], abs(r["total_loss"] - (cal + cyc)))
                worst["cost"] = max(worst["cost"], abs(r["forecast_cost_usd"] - cost))
                worst["objective"] = max(worst["objective"], abs(r["objective_usd"] - (cost + price * (cal + cyc))))
                worst["components"] = max(worst["components"], abs(cyc - (long_inc + brk_inc)))
                min_cal, min_cyc = min(min_cal, r["calendar_loss"]), min(min_cyc, r["cycle_loss"])
                b1 &= (r["calendar_loss"] == cal and r["cycle_loss"] == cyc and r["total_loss"] == cal + cyc and r["forecast_cost_usd"] == cost
                       and r["objective_usd"] == cost + price * (cal + cyc) and abs(cyc - (long_inc + brk_inc)) < 1e-15 and len(traj) == 24)
                bounded = 1.0 - final.q_loss_cal - final.q_loss_cyc < sp_new.SoH_EOL
                b3 &= (r["calendar_loss"] >= 0 and r["cycle_loss"] >= 0 and r["total_loss"] == r["calendar_loss"] + r["cycle_loss"]
                       and (final.soh_true == sp_new.SoH_EOL if bounded else math.isclose(1 - final.soh_true, final.q_loss_cal + final.q_loss_cyc, abs_tol=1e-14)))
            feasible = [r for r in rows if r["restoration_feasible"]]
            winner = next(r for r in rows if r["selected"])
            if feasible:
                cyc_f = [r["cycle_loss"] for r in feasible]
                spread_usd_max = max(spread_usd_max, price * (max(cyc_f) - min(cyc_f)))
                cal_choice = min(feasible, key=lambda r: r["forecast_cost_usd"] + price * r["calendar_loss"])
                selection_differs_bounded += int(cal_choice["charge_start"] != winner["charge_start"])
            if name in in_service:
                tr, end, dg = NEW["_sage_run_cycle_day"](state, as_actual(NEW, d), commands, sp_new, law_new, 0.5, 1.0)
                if len(tr) == 24:
                    executed_days += 1
                    worst["executed_calendar"] = max(worst["executed_calendar"], abs(winner["calendar_loss"] - (end.q_loss_cal - state.q_loss_cal)))
                    worst["executed_cycle"] = max(worst["executed_cycle"], abs(winner["cycle_loss"] - (end.q_loss_cyc - state.q_loss_cyc)))
                    worst["executed_soh"] = max(worst["executed_soh"], abs((state.soh_true - end.soh_true) - winner["total_loss"]))
                    b2 &= (math.isclose(winner["calendar_loss"], end.q_loss_cal - state.q_loss_cal, abs_tol=1e-14) and math.isclose(winner["cycle_loss"], end.q_loss_cyc - state.q_loss_cyc, abs_tol=1e-14)
                           and math.isclose(state.soh_true - end.soh_true, winner["total_loss"], abs_tol=1e-14) and winner["soc"] == [x.soc_true for x in tr]
                           and math.isclose(winner["forecast_cost_usd"], sum(e.p_market * p / 1000 for e, p in zip(as_actual(NEW, d), dg["P_grid_ch_realized_kw"])), abs_tol=1e-12))
                else:
                    skipped_executed += 1
    measured["B_candidates_examined"] = n_candidates
    measured["B_state_day_pairs"] = len(states) * len(DAY_INDEX)
    measured["B_largest_differences"] = worst
    measured["B_smallest_calendar_loss"] = min_cal
    measured["B_smallest_cycle_loss"] = min_cyc
    measured["B_executed_days_compared"] = executed_days
    measured["B_executed_days_skipped_because_the_module_retired_inside_the_day"] = skipped_executed
    measured["B_days_where_calendar_only_choice_differs_from_selected"] = selection_differs_bounded
    measured["B_largest_cycling_term_spread_across_feasible_candidates_usd"] = spread_usd_max
    checks["B1_candidate_charge_is_calendar_plus_long_term_cycling_plus_breakin_from_the_cost_trajectory"] = bool(b1)
    checks["B2_predicted_increments_equal_the_executed_day_from_identical_states"] = bool(b2) and executed_days >= 24
    checks["B3_no_negative_loss_and_no_double_counting"] = bool(b3) and min_cal >= 0 and min_cyc >= 0
    checks["B3_scheduler_leaves_its_input_state_unchanged"] = bool(input_preserved)
    # break-in carried: the state with break-in keeps it and the candidate charge contains its increment (zero below the gate)
    st = state_in(NEW, states["aged_with_breakin"])
    _, rows_b = NEW["select_shared_day"](st, day(env_new, 45), sp_new, law_new)
    hot = replace(sp_new, gasper_breakin_efc_per_day=0.1)      # a gate low enough that the day's cycling activates break-in
    law_hot = NEW["GasperLongTerm"].from_params(asdict(hot))
    _, rows_hot = NEW["select_shared_day"](st, day(env_new, 45), hot, law_hot)
    measured["B_breakin_increment_with_gate_lowered_to_0p1_efc_per_day"] = [r["cycle_loss"] - q["cycle_loss"] for r, q in zip(rows_hot, rows_b)][:3]
    checks["B1_enabled_breakin_enters_the_candidate_charge"] = all(r["cycle_loss"] > q["cycle_loss"] and r["total_loss"] == r["calendar_loss"] + r["cycle_loss"] and r["calendar_loss"] == q["calendar_loss"] for r, q in zip(rows_hot, rows_b))

    # ------------------------------------------------------------------ B4: a cycling-only contrast changes the objective
    no_cal = replace(sp_new, calendar_loss_scale=0.0)
    st = state_in(NEW, states["aged_soh_0p90"])
    _, rows_nc = NEW["select_shared_day"](st, day(env_new, 100), no_cal, NEW["GasperLongTerm"].from_params(asdict(no_cal)))
    _, rows_nc_old = OLD["select_shared_day"](state_in(OLD, states["aged_soh_0p90"]), day(env_old, 100), replace(sp_old, capacity_kwh=6100.0, calendar_loss_scale=0.0),
                                              OLD["GasperLongTerm"].from_params(asdict(replace(sp_old, capacity_kwh=6100.0, calendar_loss_scale=0.0))))
    checks["B4_cycling_only_contrast_changes_the_objective"] = (all(r["calendar_loss"] == 0 and r["cycle_loss"] > 0 and r["objective_usd"] == r["forecast_cost_usd"] + price * r["cycle_loss"] for r in rows_nc)
        and all(r["objective_usd"] == r["forecast_cost_usd"] for r in rows_nc_old) and all(a["objective_usd"] > b["objective_usd"] for a, b in zip(rows_nc, rows_nc_old)))
    double = replace(sp_new, cycle_loss_scale=2.0 * sp_new.cycle_loss_scale)
    _, rows_2 = NEW["select_shared_day"](st, day(env_new, 100), double, NEW["GasperLongTerm"].from_params(asdict(double)))
    _, rows_1 = NEW["select_shared_day"](st, day(env_new, 100), sp_new, law_new)
    measured["B4_cycle_term_usd_at_scale_1_and_2"] = [price * rows_1[0]["cycle_loss"], price * rows_2[0]["cycle_loss"]]
    checks["B4_doubling_the_cycling_scale_raises_the_charged_loss"] = all(b["cycle_loss"] > a["cycle_loss"] and b["objective_usd"] > a["objective_usd"] for a, b in zip(rows_1, rows_2))
    two_hour = replace(sp_new, num_discharge_hours=2)
    _, rows_2h = NEW["select_shared_day"](st, day(env_new, 100), two_hour, NEW["GasperLongTerm"].from_params(asdict(two_hour)))
    measured["B4_cycle_loss_four_hour_and_two_hour_duty"] = [rows_1[0]["cycle_loss"], rows_2h[0]["cycle_loss"]]
    checks["B4_two_duties_are_charged_different_cycling_loss"] = rows_2h[0]["cycle_loss"] < rows_1[0]["cycle_loss"]

    # ------------------------------------------------------------------ B5: zero price recovers the price-only choice
    zero = replace(sp_new, degradation_price_usd_per_unit_fade=0.0)
    price_rule = replace(sp_new, charge_scheduler="price")
    b5 = True
    moved = 0
    for name, f in states.items():
        for k in DAY_INDEX:
            st = state_in(NEW, f)
            _, r0 = NEW["select_shared_day"](st, day(env_new, k), zero, law_new)
            _, rp = NEW["select_shared_day"](st, day(env_new, k), price_rule, law_new)
            _, rd = NEW["select_shared_day"](st, day(env_new, k), sp_new, law_new)
            w0, wp, wd = (next(r for r in rows if r["selected"]) for rows in (r0, rp, rd))
            b5 &= w0["charge_start"] == wp["charge_start"] == w0["charge_start_price_rule"] and all(r["objective_usd"] == r["forecast_cost_usd"] for r in r0 + rp)
            moved += int(wd["charge_start"] != wp["charge_start"])
    measured["B5_state_day_pairs_where_the_priced_rule_charges_at_another_hour_than_the_price_rule"] = moved
    checks["B5_zero_price_recovers_the_price_only_choice"] = bool(b5)
    checks["B5_the_priced_rule_is_not_trivially_the_price_rule"] = moved > 0

    # ------------------------------------------------------------------ B6: retirement hold and energy feasibility at 6,100 kWh
    pp = NEW["PhysicsParams"].from_sage_params(sp_new)
    at_meter = sp_new.capacity_kwh * sp_new.SoH_EOL * (sp_new.SoC_max_EOL - sp_new.SoC_min_EOL) * sp_new.eta_discharge_eol
    measured["B6_available_at_meter_at_retirement_kwh"] = at_meter
    checks["B6_four_hour_obligation_met_at_retirement"] = at_meter >= sp_new.P_dis * sp_new.num_discharge_hours
    errors = []
    for i in range(201):
        soh = 0.8 + 0.2 * i / 200
        age = NEW["compute_degradation_progress"](float(soh), sp_new.SoH_EOL)
        original = 0.95 - (0.95 - 0.90) * (1 - soh) / (1 - 0.70)
        errors += [abs(NEW["compute_efficiency"](pp, age) - original), abs(NEW["compute_charge_efficiency"](pp, age) - original)]
    measured["B6_efficiency_curve_max_error"] = max(errors)
    checks["B6_efficiency_curve_against_state_of_health_preserved"] = max(errors) < 1e-14
    aged = replace(initial, soh_true=0.800001, q_loss_cal=0.199999, q_loss_cyc=0.0, q_loss_cyc_breakin=0.0, soc_true=0.5)
    acmd, aaudit = NEW["build_shared_schedule"](env_new[:72], sp_new, law_new, aged)
    astates, afinal, _ = NEW["sage_simulate_trajectory"](aged, env_new[:72], acmd, sp_new, gradient_factor=0.5, quality_factor=1.0)
    checks["B6_module_retires_and_planning_reference_is_held_at_the_threshold"] = (afinal.soh_true <= 0.8 and 0 < len(astates) < 72 and all(r["reference_soh_for_physics"] >= 0.8 for r in aaudit)
        and any(r["reference_bounded_at_retirement"] for r in aaudit))
    at_limit = replace(aged, soh_true=0.8, q_loss_cal=0.2)
    stop, _, _ = NEW["sage_simulate_trajectory"](at_limit, env_new[:24], acmd[:24], sp_new, gradient_factor=0.5, quality_factor=1.0)
    checks["B6_module_at_the_threshold_stops_immediately"] = len(stop) == 0
    delivered = []
    derate = []
    for name in ["near_retirement_soh_0p8004", "planning_reference_past_retirement", "fresh", "aged_soh_0p90"]:
        for k in DAY_INDEX:
            st = state_in(NEW, states[name])
            commands, rows = NEW["select_shared_day"](st, day(env_new, k), sp_new, law_new)
            w = next(r for r in rows if r["selected"])
            delivered.append((name, k, w["forecast_discharge_kwh"], w["restoration_feasible"]))
            tr, end, dg = NEW["_sage_run_cycle_day"](st, as_actual(NEW, day(env_new, k)), commands, sp_new, law_new, 0.5, 1.0, planning=True)
            derate.append(max(dg["block_derate_firm_kw"]) if dg.get("block_derate_firm_kw") else 0.0)
    obligation = sp_new.P_dis * sp_new.num_discharge_hours
    measured["B6_smallest_forecast_delivery_kwh"] = min(x[2] for x in delivered)
    measured["B6_largest_firm_derate_kw"] = max(derate)
    checks["B6_full_block_delivered_and_restored_at_every_tested_age"] = all(abs(x[2] - obligation) < 1e-6 and x[3] for x in delivered) and max(derate) == 0.0

    # ------------------------------------------------------------------ C: the parent code and the release code side by side
    c_rows = c_price = c_select = True
    largest_obj = 0.0
    compared = 0
    differs = 0
    for capacity in (6100.0, 7055.0):
        for scheduler in ("degradation_aware", "price"):
            a_sp = replace(sp_old, capacity_kwh=capacity, charge_scheduler=scheduler)
            b_sp = replace(sp_new, capacity_kwh=capacity, charge_scheduler=scheduler)
            assert asdict(a_sp) == asdict(b_sp)
            a_law, b_law = OLD["GasperLongTerm"].from_params(asdict(a_sp)), NEW["GasperLongTerm"].from_params(asdict(b_sp))
            for name, f in states.items():
                for k in DAY_INDEX:
                    ca, ra = OLD["select_shared_day"](state_in(OLD, f), day(env_old, k), a_sp, a_law)
                    cb, rb = NEW["select_shared_day"](state_in(NEW, f), day(env_new, k), b_sp, b_law)
                    c_rows &= len(ra) == len(rb) and [x.P_dispatch_kw for x in ca] == [x.P_dispatch_kw for x in cb] or scheduler == "degradation_aware"
                    for x, y in zip(ra, rb):
                        compared += 1
                        for key in x:
                            if key == "objective_usd" and scheduler == "degradation_aware":
                                gap = abs(y[key] - (x[key] + price * y["cycle_loss"]))
                                largest_obj = max(largest_obj, gap)
                                c_rows &= gap <= 1e-9 * max(1.0, abs(x[key]))
                            elif key in ("selected", "charge_start_price_rule") and scheduler == "degradation_aware":
                                continue
                            else:
                                c_rows &= x[key] == y[key]
                        c_rows &= set(y) - set(x) == {"cycle_loss", "total_loss"}
                    wa, wb = next(r for r in ra if r["selected"]), next(r for r in rb if r["selected"])
                    if scheduler == "price":
                        c_price &= wa["charge_start"] == wb["charge_start"] and all(x["objective_usd"] == y["objective_usd"] for x, y in zip(ra, rb)) and [x.P_dispatch_kw for x in ca] == [x.P_dispatch_kw for x in cb]
                    else:
                        differs += int(wa["charge_start"] != wb["charge_start"])
    measured["C_candidate_rows_compared"] = compared
    measured["C_largest_objective_difference_from_parent_plus_price_times_cycling_usd"] = largest_obj
    measured["C_state_day_pairs_where_release_selects_another_hour_than_parent_code"] = differs
    checks["C1_every_field_the_parent_computes_is_reproduced_and_the_objective_differs_by_price_times_cycling"] = bool(c_rows)
    checks["C2_price_rule_is_untouched"] = bool(c_price)
    # 60-day integration under the price rule, parent code against release code, 6,100 kWh
    a_sp, b_sp = replace(sp_old, capacity_kwh=6100.0, charge_scheduler="price"), replace(sp_new, charge_scheduler="price")
    ca, aa = OLD["build_shared_schedule"](env_old[:n60], a_sp, OLD["GasperLongTerm"].from_params(asdict(a_sp)), OLD["make_initial_state"](a_sp))
    cb, ab = NEW["build_shared_schedule"](env_new[:n60], b_sp, NEW["GasperLongTerm"].from_params(asdict(b_sp)), NEW["make_initial_state"](b_sp))
    ta, fa, _ = OLD["sage_simulate_trajectory"](OLD["make_initial_state"](a_sp), env_old[:n60], ca, a_sp, gradient_factor=0.5, quality_factor=1.0)
    tb, fb, _ = NEW["sage_simulate_trajectory"](NEW["make_initial_state"](b_sp), env_new[:n60], cb, b_sp, gradient_factor=0.5, quality_factor=1.0)
    checks["C3_sixty_day_price_rule_run_identical_under_both_notebooks"] = ([x.P_dispatch_kw for x in ca] == [x.P_dispatch_kw for x in cb] and all(all(x[k] == y[k] for k in x) for x, y in zip(aa, ab))
        and len(ta) == len(tb) == n60 and all(asdict(x) == asdict(y) for x, y in zip(ta, tb)))
    # 60-day integration under the priced rule: the measurement the reviewer asked for, on a bounded window
    a_sp, b_sp = replace(sp_old, capacity_kwh=6100.0), sp_new
    ca, aa = OLD["build_shared_schedule"](env_old[:n60], a_sp, OLD["GasperLongTerm"].from_params(asdict(a_sp)), OLD["make_initial_state"](a_sp))
    same_hours = sum(int(x["charge_start"] == y["charge_start"]) for x, y in zip(aa, audit60))
    measured["C4_days_of_sixty_with_the_same_charging_hour_under_calendar_only_and_total_loss"] = same_hours
    measured["C4_sixty_day_trajectories_identical"] = [x.P_dispatch_kw for x in ca] == [x.P_dispatch_kw for x in cmd60]
    notes["C4"] = "A measurement, not a pass condition: the release is allowed to choose another hour than the calendar-only rule. The whole-life measurement is recorded during calibration."

    metadata = NEW["model_metadata"](sp_new)
    checks["A8_metadata_states_the_charge_and_the_schema_is_unchanged"] = ("scheduler_degradation_charge" in metadata and metadata["output_schema"] == OLD["SAGE_OUTPUT_SCHEMA"] == NEW["SAGE_OUTPUT_SCHEMA"]
        and metadata["notebook_sha256"] == sha(RELEASE / "SAGE.ipynb"))

    report = {"machine": platform.node(), "written": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
              "release_sha256": manifest["sha256"], "parent_sha256": manifest["parent_sha256"],
              "checks": checks, "all_passed": all(checks.values()), "checks_total": len(checks), "checks_true": sum(checks.values()),
              "measurements": measured, "notes": notes, "states": states, "days": DAY_INDEX, "initial_guess_price": price, "wall_seconds": time.perf_counter() - t0,
              "scope": "Bounded implementation verification on STEVE_ASUS by the lane that wrote the change. Not an independent review, not a lifetime result."}
    (OUT / "VERIFICATION.json").write_text(json.dumps(report, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("states", "measurements")}, indent=1))
    print(json.dumps({k: v for k, v in measured.items() if k != "notebook_diff"}, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
