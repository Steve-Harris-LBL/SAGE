r"""Requests FROM-DELL17-933 and 934 (Sage 28, 2026-10-12), run on STEVE_ASUS by the Asus SAGE session on 2026-10-12.

933: one row per module per simulation year (year k = rows (k-1)*8760 .. k*8760-1 of the module's own hourly record, the
retirement year kept and flagged as partial), from the raw hourly records of the 6,100 kWh production fleets
asus_run2\fleet_baseline and asus_run2\fleet_price. Columns as the request names them; each is computed from the record:
  soh_true_end, soh_meas_end      last hourly SoH_SAGE_Truth / SoH_Measured of the year
  soh_meas_mean                   mean of SoH_Measured over the year
  v_discharge_end_mean(_meas)     mean over the year's days of V_Terminal_SAGE_Truth (V_Terminal_Measured) at the last hour of
                                  the day with P_dis > 0; days without discharge are skipped and counted (discharge_days)
  v_daily_swing_mean(_meas)       mean over days of (max - min) of V_Terminal_SAGE_Truth (V_Terminal_Measured) within the day
  t_cell_max, t_cell_meas_max     annual maxima of T_cell_SAGE_Truth and T_cell_Measured
  t_rise_daily_mean(_meas)        mean over days of (daily max T_cell_SAGE_Truth (T_cell_Measured) minus Temp_Ambient at the
                                  hour of that maximum; first hour on a tie)
  i_discharge_max                 annual maximum of Current_A_SAGE_Truth over hours with P_dis > 0 (discharge current is
                                  positive in these records; checked per file)
  q_loss_cal_end, q_loss_cyc_long_term_end   last hourly q_loss_cal / q_loss_cyc_long_term of the year
Days are calendar days of t_timestamp. Every record starts at 2025-01-01 00:00 and steps by exactly one hour (checked per
file: first stamp, and last stamp = first + (rows - 1) hours), so the calendar day of row r is r // 24 and every year block
of 8,760 rows holds 365 whole days; only the retirement year's last day can be partial (flagged by last_day_partial).

934: SoH_SAGE_Truth at elapsed hours 8,760, 43,800 and 87,600 (row h - 1: the state after h hours, the convention that
reproduces year_end_6100_<arm>.csv), fleet mean, 5th and 95th percentile (numpy linear quantile, as analyze_completed.py).

Read only. Usage: python extract_measured_vs_true.py [--workers 3] [--ids 0,1,2 --tag test]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN2 = HERE.parents[1]
ARMS = {"baseline": RUN2 / "fleet_baseline", "price": RUN2 / "fleet_price"}
HPY = 8760
BAND_HOURS = (8760, 43800, 87600)
COLS = ["battery_index", "quality_factor", "vertical_pos", "t_timestamp", "Temp_Ambient", "T_cell_SAGE_Truth", "SoH_SAGE_Truth",
        "T_cell_Measured", "SoH_Measured", "P_dis", "Current_A_SAGE_Truth", "V_Terminal_SAGE_Truth", "V_Terminal_Measured",
        "q_loss_cal", "q_loss_cyc_long_term"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def by_day(x: np.ndarray) -> np.ndarray:
    n = len(x); nd = -(-n // 24)
    out = np.full(nd * 24, np.nan); out[:n] = x
    return out.reshape(nd, 24)


def one(args: tuple[str, int]) -> dict:
    arm, i = args
    path = ARMS[arm] / "hourly_records" / f"battery_{i:04d}.csv.gz"
    df = pd.read_csv(path, usecols=COLS)
    n = len(df)
    if int(df.battery_index.iloc[0]) != i or df.battery_index.nunique() != 1:
        raise ValueError(f"{path.name}: battery_index is not {i}")
    t0, t1 = pd.Timestamp(df.t_timestamp.iloc[0]), pd.Timestamp(df.t_timestamp.iloc[-1])
    if t0 != pd.Timestamp("2025-01-01 00:00:00") or t1 - t0 != pd.Timedelta(hours=n - 1):
        raise ValueError(f"{path.name}: timestamps are not contiguous hours from 2025-01-01 00:00 ({t0} .. {t1}, {n} rows)")
    a = {c: df[c].to_numpy(dtype=float) for c in COLS if c not in ("battery_index", "t_timestamp")}
    dis_all = a["P_dis"] > 0
    if np.any(a["Current_A_SAGE_Truth"][dis_all] <= 0):
        raise ValueError(f"{path.name}: non-positive truth current in a discharging hour; i_discharge_max would be ambiguous")
    rows = []
    nyears = -(-n // HPY)
    for k in range(nyears):
        s, e = k * HPY, min((k + 1) * HPY, n)
        sl = slice(s, e); m = e - s
        dis = by_day(dis_all[sl].astype(float)) > 0
        has = dis.any(axis=1)
        last = 23 - np.argmax(dis[:, ::-1], axis=1)
        vt, vm = by_day(a["V_Terminal_SAGE_Truth"][sl]), by_day(a["V_Terminal_Measured"][sl])
        tt, tm, ta = by_day(a["T_cell_SAGE_Truth"][sl]), by_day(a["T_cell_Measured"][sl]), by_day(a["Temp_Ambient"][sl])
        d = np.arange(vt.shape[0])
        jt, jm = np.nanargmax(tt, axis=1), np.nanargmax(tm, axis=1)
        idis = a["Current_A_SAGE_Truth"][sl][dis_all[sl]]
        rows.append({
            "id": i, "quality_factor": a["quality_factor"][0], "vertical_pos": a["vertical_pos"][0], "year": k + 1,
            "hours_in_year": m, "partial_year": m < HPY, "days_in_year": vt.shape[0], "last_day_partial": m % 24 != 0,
            "discharge_days": int(has.sum()),
            "soh_true_end": a["SoH_SAGE_Truth"][e - 1], "soh_meas_end": a["SoH_Measured"][e - 1],
            "soh_meas_mean": float(np.mean(a["SoH_Measured"][sl])),
            "v_discharge_end_mean": float(np.mean(vt[d[has], last[has]])) if has.any() else np.nan,
            "v_discharge_end_meas_mean": float(np.mean(vm[d[has], last[has]])) if has.any() else np.nan,
            "v_daily_swing_mean": float(np.mean(np.nanmax(vt, axis=1) - np.nanmin(vt, axis=1))),
            "v_daily_swing_meas_mean": float(np.mean(np.nanmax(vm, axis=1) - np.nanmin(vm, axis=1))),
            "t_cell_max": float(np.max(a["T_cell_SAGE_Truth"][sl])), "t_cell_meas_max": float(np.max(a["T_cell_Measured"][sl])),
            "t_rise_daily_mean": float(np.mean(tt[d, jt] - ta[d, jt])),
            "t_rise_daily_meas_mean": float(np.mean(tm[d, jm] - ta[d, jm])),
            "i_discharge_max": float(idis.max()) if len(idis) else np.nan,
            "q_loss_cal_end": a["q_loss_cal"][e - 1], "q_loss_cyc_long_term_end": a["q_loss_cyc_long_term"][e - 1],
        })
    band = {str(h): (a["SoH_SAGE_Truth"][h - 1] if n >= h else np.nan) for h in BAND_HOURS}
    return {"arm": arm, "id": i, "rows": rows, "band": band, "n_hours": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ids", type=str, default=None, help="comma-separated test ids; writes under test_<tag>/ only")
    ap.add_argument("--tag", type=str, default="test")
    a = ap.parse_args()
    if platform.node().upper() != "STEVE_ASUS":
        raise RuntimeError("The hourly records live on STEVE_ASUS")
    ids = [int(x) for x in a.ids.split(",")] if a.ids else list(range(1000))
    out = HERE if a.ids is None else HERE / f"test_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(arm, i) for arm in ARMS for i in ids]
    res = []
    with Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap(one, jobs, chunksize=4), 1):
            res.append(r)
            if j % 100 == 0 or j == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} {j}/{len(jobs)} files, {time.time() - t0:.0f} s", flush=True)
    manifest = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": platform.node(), "script": Path(__file__).name,
                "script_sha256": sha(Path(__file__)), "request": "FROM-DELL17-933 and 934", "seconds": round(time.time() - t0, 1),
                "modules": len(ids), "arms": {}}
    for arm, folder in ARMS.items():
        rr = [r for r in res if r["arm"] == arm]
        table = pd.DataFrame([row for r in sorted(rr, key=lambda r: r["id"]) for row in r["rows"]])
        csv = out / f"{arm}_module_year.csv"
        table.to_csv(csv, index=False, float_format="%.17g")
        life = pd.read_csv(folder / "sage_fleet_lifespans.csv").set_index("asset_id")
        hours = {r["id"]: r["n_hours"] for r in rr}
        bad_len = [i for i in hours if abs(hours[i] / HPY - life.loc[i, "lifespan_years"]) > 1e-9]
        ye = pd.read_csv(HERE.parent / f"year_end_6100_{arm}.csv")
        ye = ye[ye.observed].set_index(["id", "year"])
        full = table[~table.partial_year].set_index(["id", "year"])
        common = full.index.intersection(ye.index)
        d_soh = float(np.max(np.abs(full.loc[common, "soh_true_end"].to_numpy() - ye.loc[common, "soh"].to_numpy()))) if len(common) else None
        d_cal = float(np.max(np.abs(full.loc[common, "q_loss_cal_end"].to_numpy() - ye.loc[common, "q_loss_cal"].to_numpy()))) if len(common) else None
        band = {}
        bins = pd.read_csv(HERE.parent / f"{arm}_capacity_by_730h_bin.csv").set_index("elapsed_hours")
        for h in BAND_HOURS:
            v = np.array([r["band"][str(h)] for r in rr], dtype=float)
            inservice = int(np.isfinite(v).sum()); v = v[np.isfinite(v)]
            rec = {"modules_in_service": inservice, "mean_soh": float(v.mean()), "p05_soh": float(np.quantile(v, .05)), "p95_soh": float(np.quantile(v, .95))}
            if h in bins.index and a.ids is None:
                b = bins.loc[h]
                rec["capacity_by_730h_bin"] = {"observed_at_boundary": int(b.observed_at_boundary), "mean_soh": float(b.mean_soh), "p05_soh": float(b.p05_soh), "p95_soh": float(b.p95_soh)}
                rec["abs_diff_vs_bin"] = {k: abs(rec[k] - float(b[k])) for k in ("mean_soh", "p05_soh", "p95_soh")}
            band[str(h)] = rec
        manifest["arms"][arm] = {"input_folder": str(folder.relative_to(RUN2.parents[1])), "files_read": len(rr), "rows": len(table),
                                 "partial_year_rows": int(table.partial_year.sum()), "output_csv": csv.name, "output_sha256": sha(csv),
                                 "sage_output_schema_sha256": sha(folder / "sage_output_schema.json"),
                                 "completion_json_sha256": sha(folder / "completion.json"),
                                 "record_length_vs_lifespans_csv_mismatches": bad_len,
                                 "control_soh_true_end_vs_year_end_csv_max_abs": d_soh, "control_q_loss_cal_end_vs_year_end_csv_max_abs": d_cal,
                                 "control_rows_compared": int(len(common)), "band_check": band}
    bc = {arm: manifest["arms"][arm]["band_check"] for arm in ARMS}
    (out / "band_check.json").write_text(json.dumps({"request": "FROM-DELL17-934", "definition": "SoH_SAGE_Truth at row h-1 of each module's hourly record (state after h elapsed hours); numpy linear quantiles", "arms": bc}, indent=1), encoding="utf-8")
    (out / "extraction_manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    print("DONE", json.dumps({arm: {k: v for k, v in m.items() if k != "band_check"} for arm, m in manifest["arms"].items()}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
