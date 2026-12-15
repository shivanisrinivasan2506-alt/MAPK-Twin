"""Patient x intervention sweeps (the data behind the heatmap).

CLI:
    python -m mapk_twin.sweep [--cohort data/tcga_luad_cohort.csv] [--out results] [--combos 2]
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from . import model, patients

DEFAULT_PANEL = ["EGFRi", "EGFR_ab", "G12Ci", "RAFi", "MEKi", "ERKi"]


def intervention_columns(inhibitors=DEFAULT_PANEL, max_combo: int = 1) -> list[tuple[str, ...]]:
    cols: list[tuple[str, ...]] = []
    for k in range(1, max_combo + 1):
        cols += list(combinations(inhibitors, k))
    return cols


def has_unknown(cohort: pd.DataFrame) -> bool:
    return "unknown_tags" in cohort.columns and bool((cohort["unknown_tags"].astype(str) != "").any())


def sweep(cohort: pd.DataFrame, inhibitors=DEFAULT_PANEL, ligand: bool = True, max_combo: int = 1) -> pd.DataFrame:
    """Rows = patient_id, columns = 'baseline' + interventions.

    Values are True if the PROLIF output is still ON after the intervention.
    """
    if not cohort["patient_id"].is_unique:
        raise ValueError("patient_id must be unique in the cohort")
    if has_unknown(cohort):
        raise ValueError("cohort has UNKNOWN features; boolean sweep() would silently treat them as OFF. "
                         "Use sweep.cohort_outcomes() (three-state).")
    cols = intervention_columns(inhibitors, max_combo)
    rows = {}
    for r in cohort.itertuples(index=False):
        muts = patients.parse_tags(r.tags)
        row = {"baseline": model.proliferating(muts, (), ligand)}
        for combo in cols:
            row["+".join(combo)] = model.proliferating(muts, combo, ligand)
        rows[r.patient_id] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def response_labels(sweep_df: pd.DataFrame) -> pd.DataFrame:
    """Text version: 'suppressed' / 'persists' / 'inactive at baseline'."""
    cols = [c for c in sweep_df.columns if c != "baseline"]
    out = pd.DataFrame(index=sweep_df.index, columns=cols, dtype=object)
    for c in cols:
        out[c] = [
            "inactive at baseline" if not b else ("persists" if v else "suppressed")
            for b, v in zip(sweep_df["baseline"], sweep_df[c])
        ]
    return out


def universal_suppressors(sweep_df: pd.DataFrame) -> list[str]:
    """Interventions that switch PROLIF off in every patient (a model-structure red flag)."""
    cols = [c for c in sweep_df.columns if c != "baseline"]
    active = sweep_df["baseline"].any()
    return [c for c in cols if active and not sweep_df.loc[sweep_df["baseline"], c].any()]


def class_summary(cohort: pd.DataFrame, sweep_df: pd.DataFrame) -> pd.DataFrame:
    """Fraction of patients per genotype class in which PROLIF is suppressed."""
    cols = [c for c in sweep_df.columns if c != "baseline"]
    geno = cohort.set_index("patient_id")["genotype"].reindex(sweep_df.index)
    suppressed = (~sweep_df[cols]).astype(float)
    out = suppressed.groupby(geno).mean()
    out.insert(0, "n_patients", geno.value_counts().reindex(out.index))
    return out


# ---------------------------------------------------------------- full-cohort, three-state
def cohort_outcomes(cohort: pd.DataFrame, inhibitors=DEFAULT_PANEL, ligand: bool = True, max_combo: int = 1) -> pd.DataFrame:
    """PROLIF outcome for EVERY patient: 'ON' / 'OFF' / 'INDETERMINATE' (depends on an UNKNOWN feature).

    Rows = patient_id, columns = 'baseline' + interventions. Simulation depends only on the
    (ON-tags, UNKNOWN-tags) pair, so each distinct pair is simulated once and mapped back: exact for all patients."""
    if not cohort["patient_id"].is_unique:
        raise ValueError("patient_id must be unique in the cohort")
    unk = cohort["unknown_tags"].astype(str) if "unknown_tags" in cohort.columns else pd.Series("", index=cohort.index)
    keys = list(zip(cohort["tags"].astype(str), unk))
    cols = intervention_columns(inhibitors, max_combo)
    cache: dict[tuple[str, str], dict[str, str]] = {}
    for t, u in dict.fromkeys(keys):
        on, un = patients.parse_tags(t), patients.parse_tags(u)
        row = {"baseline": model.prolif_tri(on, un, (), ligand)}
        for combo in cols:
            row["+".join(combo)] = model.prolif_tri(on, un, combo, ligand)
        cache[(t, u)] = row
    return pd.DataFrame([cache[k] for k in keys], index=pd.Index(cohort["patient_id"].tolist(), name="patient_id"))


def outcome_summary(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Counts of ON / OFF / INDETERMINATE per column over ALL patients (denominator = every patient)."""
    rows = []
    for c in outcomes.columns:
        vc = outcomes[c].value_counts()
        rows.append({"intervention": c, "n_patients": len(outcomes), "ON": int(vc.get("ON", 0)),
                     "OFF": int(vc.get("OFF", 0)), "INDETERMINATE": int(vc.get("INDETERMINATE", 0))})
    return pd.DataFrame(rows)


def class_outcomes(cohort: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """One row per genotype class (all patients included): n_patients + outcome per intervention."""
    geno = cohort.set_index("patient_id")["genotype"].reindex(outcomes.index)
    n = geno.value_counts().rename("n_patients")
    first = outcomes.groupby(geno).first()
    return first.join(n).reset_index().rename(columns={"index": "genotype"}).sort_values("n_patients", ascending=False).set_index("genotype")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", help="cohort CSV (default: synthetic demo cohort)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--combos", type=int, default=1, help="1 = single inhibitors, 2 = also pairs")
    ap.add_argument("--no-ligand", action="store_true", help="set the growth-factor input OFF")
    args = ap.parse_args(argv)

    cohort = patients.load_cohort(args.cohort) if args.cohort else patients.synthetic_cohort()
    if not args.cohort:
        print("NOTE: no cohort given; using the SYNTHETIC demo cohort (not real patients).")
    if has_unknown(cohort) or len(cohort) > 40:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        oc = cohort_outcomes(cohort, ligand=not args.no_ligand, max_combo=args.combos)
        oc.to_csv(out / "cohort_outcomes.csv")
        outcome_summary(oc).to_csv(out / "outcome_summary.csv", index=False)
        class_outcomes(cohort, oc).to_csv(out / "class_outcomes.csv")
        print(f"Three-state / full-cohort mode: {len(oc)} patients simulated. Wrote results to {out}/")
        print(outcome_summary(oc).to_string(index=False))
        return
    res = sweep(cohort, ligand=not args.no_ligand, max_combo=args.combos)
    summ = class_summary(cohort, res)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "sweep.csv")
    response_labels(res).to_csv(out / "responses.csv")
    summ.to_csv(out / "class_summary.csv")

    print("\nFraction of patients with PROLIF suppressed, by genotype class:")
    print(summ.round(2).to_string())
    uni = universal_suppressors(res)
    if uni:
        print(f"\nCaution: suppress ALL patients (model artefact, no feedback/bypass): {uni}")
    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()
