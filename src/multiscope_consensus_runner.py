
from pathlib import Path

import pandas as pd

from ml.dependency_discovery.consensus_dependency import (
    build_consensus_dependency
)


REPORTS_DIR = Path("./reports")

SCOPES = {
    "same_stage": {
        "rf": "dependency_same_stage.csv",
        "mi": "dependency_mi_same_stage.csv",
        "xgb": "dependency_xgb_same_stage.csv",
    },
    "adjacent_stage": {
        "rf": "dependency_adjacent_stage.csv",
        "mi": "dependency_mi_adjacent_stage.csv",
        "xgb": "dependency_xgb_adjacent_stage.csv",
    },
    "entire_plant": {
        "rf": "dependency_entire_plant.csv",
        "mi": "dependency_mi_entire_plant.csv",
        "xgb": "dependency_xgb_entire_plant.csv",
    },
}


def load_report(filename, method, scope):
    path = REPORTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {method} report for {scope}: {path}"
        )

    report = pd.read_csv(path)

    required_columns = {"target", "dependency"}
    missing = required_columns - set(report.columns)

    if missing:
        raise ValueError(
            f"{path} is missing columns: {sorted(missing)}"
        )

    if report.empty:
        raise ValueError(
            f"The report is empty: {path}"
        )

    # Remove invalid rows and duplicate pairs before voting.
    report = report.dropna(
        subset=["target", "dependency"]
    ).copy()

    report["target"] = report["target"].astype(str).str.strip()
    report["dependency"] = (
        report["dependency"].astype(str).str.strip()
    )

    report = report[
        (report["target"] != "")
        & (report["dependency"] != "")
        & (report["target"] != report["dependency"])
    ]

    report = report.drop_duplicates(
        subset=["target", "dependency"]
    )

    return report


def run_multiscope_consensus():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_scope_reports = []

    for scope, files in SCOPES.items():
        print(f"\n{'=' * 55}")
        print(f"CONSENSUS: {scope.upper()}")
        print(f"{'=' * 55}")

        rf = load_report(files["rf"], "RF", scope)
        mi = load_report(files["mi"], "MI", scope)
        xgb = load_report(files["xgb"], "XGBoost", scope)

        # Existing voting logic: one vote per method
        # when a target-dependency pair appears in its report.
        consensus = build_consensus_dependency(
            rf,
            mi,
            xgb
        )

        if consensus.empty:
            print(f"No consensus pairs found for {scope}.")
            continue

        consensus["scope"] = scope

        # Scope-specific output
        output_path = (
            REPORTS_DIR / f"dependency_consensus_{scope}.csv"
        )

        consensus.to_csv(output_path, index=False)

        all_scope_reports.append(consensus)

        print(f"RF report rows: {len(rf)}")
        print(f"MI report rows: {len(mi)}")
        print(f"XGBoost report rows: {len(xgb)}")
        print(f"Consensus pairs: {len(consensus)}")
        print(f"Saved: {output_path}")

    if not all_scope_reports:
        raise RuntimeError(
            "No consensus reports were generated."
        )

    # Combine the three scopes without losing scope information.
    combined = pd.concat(
        all_scope_reports,
        ignore_index=True
    )

    combined = combined[
        ["target", "dependency", "votes", "scope"]
    ].sort_values(
        by=["scope", "target", "votes"],
        ascending=[True, True, False]
    )

    combined_path = (
        REPORTS_DIR / "dependency_consensus_all_scopes.csv"
    )

    combined.to_csv(combined_path, index=False)

    # Preserve compatibility with code that reads the old
    # dependency_consensus.csv filename.
    same_stage = combined[
        combined["scope"] == "same_stage"
    ].drop(columns=["scope"])

    same_stage.to_csv(
        REPORTS_DIR / "dependency_consensus.csv",
        index=False
    )

    print(f"\n{'=' * 55}")
    print("MULTI-SCOPE CONSENSUS COMPLETED")
    print(f"{'=' * 55}")
    print(f"Combined dependency pairs: {len(combined)}")
    print(f"Saved: {combined_path}")
    print(
        "Updated legacy output: "
        "reports/dependency_consensus.csv"
    )

    return combined


if __name__ == "__main__":
    run_multiscope_consensus()
