from pathlib import Path
import pandas as pd

from ml.dependency_discovery.dependency_stability import (
    calculate_algorithm_agreement
)

REPORTS_DIR = Path("./reports")


def run_algorithm_agreement():

    input_path = REPORTS_DIR / "dependency_consensus_all_scopes.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Consensus report not found: {input_path}"
        )

    print("\nLoading multi-scope consensus report...")

    consensus = pd.read_csv(input_path)

    print(f"Input rows: {len(consensus)}")

    agreement_report = calculate_algorithm_agreement(consensus)

    output_path = REPORTS_DIR / "dependency_algorithm_agreement.csv"

    agreement_report.to_csv(output_path, index=False)

    print("\n" + "=" * 55)
    print("ALGORITHM AGREEMENT ANALYSIS COMPLETED")
    print("=" * 55)

    print(f"Total dependency records: {len(agreement_report)}")
    print(
        "Average algorithm agreement:",
        round(agreement_report["algorithm_agreement"].mean(), 4)
    )

    print("\nAgreement distribution:")

    print(
        agreement_report["votes"]
        .value_counts()
        .sort_index()
        .rename(index={
            1: "One vote",
            2: "Two votes",
            3: "Three votes"
        })
    )

    print(f"\nSaved report: {output_path}")

    return agreement_report


if __name__ == "__main__":
    run_algorithm_agreement()
