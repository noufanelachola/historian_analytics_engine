
import pandas as pd


def calculate_algorithm_agreement(consensus_df):
    """
    Calculate algorithm agreement for every target-dependency
    pair within its respective scope.

    Agreement = votes / 3
    """

    required_columns = {
        "target",
        "dependency",
        "votes",
        "scope"
    }

    missing_columns = required_columns - set(consensus_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    report = consensus_df.copy()

    # Remove accidental whitespace
    for column in ["target", "dependency", "scope"]:
        report[column] = report[column].astype(str).str.strip()

    # Validate vote values
    report["votes"] = pd.to_numeric(
        report["votes"], errors="coerce"
    )

    if report["votes"].isna().any():
        raise ValueError("Invalid or missing vote values detected.")

    if not report["votes"].isin([1, 2, 3]).all():
        raise ValueError("Votes must be 1, 2, or 3.")

    # Each algorithm contributes one vote.
    report["algorithm_agreement"] = report["votes"] / 3

    # Ensure each target-dependency pair occurs only once per scope.
    duplicate_mask = report.duplicated(
        subset=["target", "dependency", "scope"]
    )

    if duplicate_mask.any():
        raise ValueError(
            "Duplicate target-dependency pairs found within a scope."
        )

    # Arrange the output
    report = report[
        [
            "target",
            "dependency",
            "scope",
            "votes",
            "algorithm_agreement"
        ]
    ]

    report = report.sort_values(
        by=["scope", "target", "algorithm_agreement"],
        ascending=[True, True, False]
    ).reset_index(drop=True)

    return report
