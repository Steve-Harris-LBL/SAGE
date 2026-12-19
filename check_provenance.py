r"""Provenance guard: refuse to run when the parameter paperwork disagrees.

Cross-checks SAGE\sage_params.csv (the values the simulator actually uses)
against parameter_provenance.csv (the record of where each value came from).
The written rule is that every parameter has a provenance row; this script is
the mechanism. Run standalone:

    python check_provenance.py

or from the notebook / a runner:

    from check_provenance import check_provenance
    check_provenance()   # raises ProvenanceError on any failure

FAILURES (exit code 1 / ProvenanceError):
  - a parameter in sage_params.csv with no provenance row
  - a provenance row for a parameter that no longer exists (orphan)
  - a value that differs between the two files (the tampering case: someone
    changed the value the model runs on without touching the record)
  - an unknown provenance class
  - class 'chosen' with an empty rationale (the README says the rationale is
    what distinguishes chosen from assumed)
  - class 'retrieved' with no source named

WARNINGS (printed, never fatal):
  - class 'inherited' (provenance unknown): allowed to run, but the repo rule
    is that no inherited parameter may appear in a submitted manuscript.

Paths are resolved relative to this file, so it works from any cwd.
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_CSV = os.path.join(HERE, "SAGE", "sage_params.csv")
PROVENANCE_CSV = os.path.join(HERE, "parameter_provenance.csv")

VALID_CLASSES = {
    "retrieved", "anchored", "fitted", "chosen", "convention",
    "inherited", "assumed", "defined",
}

EMPTY = {"", "none", "unknown", "n/a", "na"}


class ProvenanceError(RuntimeError):
    pass


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _param_value(row):
    """The single non-empty value field of a sage_params row, as a string."""
    for col in ("value_float", "value_str", "value_bool", "value_list"):
        v = (row.get(col) or "").strip()
        if v != "":
            return v
    return ""


def _values_match(a, b):
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        pass
    # list-valued parameters: compare element-wise, tolerant of spacing
    sa = [x.strip() for x in a.split(",")]
    sb = [x.strip() for x in b.split(",")]
    if len(sa) == len(sb) and len(sa) > 1:
        try:
            return all(float(x) == float(y) for x, y in zip(sa, sb))
        except ValueError:
            return sa == sb
    return False


def check_provenance(params_csv=PARAMS_CSV, provenance_csv=PROVENANCE_CSV,
                     verbose=True):
    params = {r["name"].strip(): r for r in _read_csv(params_csv) if r.get("name", "").strip()}
    prov = {r["parameter"].strip(): r for r in _read_csv(provenance_csv) if r.get("parameter", "").strip()}

    failures, warnings = [], []

    for name in params:
        if name not in prov:
            failures.append(f"'{name}' is in sage_params.csv but has NO provenance row")
    for name in prov:
        if name not in params:
            failures.append(f"provenance row '{name}' is an ORPHAN: no such parameter in sage_params.csv")

    for name in sorted(set(params) & set(prov)):
        p_val = _param_value(params[name])
        v_val = (prov[name].get("value") or "").strip()
        cls = (prov[name].get("provenance_class") or "").strip().lower()

        if not _values_match(p_val, v_val):
            failures.append(
                f"'{name}' VALUE MISMATCH: sage_params.csv has '{p_val}' but "
                f"parameter_provenance.csv records '{v_val}' — one was changed "
                f"without updating the other"
            )
        if cls not in VALID_CLASSES:
            failures.append(f"'{name}' has unknown provenance class '{cls}'")
        elif cls == "chosen" and (prov[name].get("rationale") or "").strip().lower() in EMPTY:
            failures.append(f"'{name}' is classed 'chosen' but its rationale is empty")
        elif cls == "retrieved" and (prov[name].get("source") or "").strip().lower() in EMPTY:
            failures.append(f"'{name}' is classed 'retrieved' but names no source")
        elif cls == "inherited":
            warnings.append(
                f"'{name}' is 'inherited' (origin unknown) — may not appear in "
                f"a submitted manuscript until reclassified"
            )

    if verbose:
        for w in warnings:
            print(f"PROVENANCE WARNING: {w}")
    if failures:
        msg = (
            f"PROVENANCE CHECK FAILED ({len(failures)} problem(s)) — "
            f"refusing to run until the record matches the parameters:\n  - "
            + "\n  - ".join(failures)
        )
        raise ProvenanceError(msg)
    if verbose:
        print(
            f"Provenance check passed: {len(params)} parameters, every one "
            f"with a matching provenance row and value "
            f"({len(warnings)} inherited-class warning(s))."
        )
    return True


if __name__ == "__main__":
    try:
        check_provenance()
    except ProvenanceError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
