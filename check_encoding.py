"""Detect and repair common mojibake in the project CSV and notebook text."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


CSV_PATH = Path("Bank_Churn.csv")
NOTEBOOK_PATH = Path("Bank_Customer_Segmentation.ipynb")

REPLACEMENTS = {
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "-",
    "â€”": "-",
    "â†’": "->",
    "Â": "",
}

SUSPICIOUS_MARKERS = ("\ufffd", "Ã", "Â", "â€", "â€™", "â€œ", "ðŸ")


def has_suspicious_text(value: object) -> bool:
    text = str(value)
    return any(marker in text for marker in SUSPICIOUS_MARKERS)


def repair_recoverable_text(value: object) -> object:
    if not isinstance(value, str):
        return value

    repaired = value
    for broken, corrected in REPLACEMENTS.items():
        repaired = repaired.replace(broken, corrected)
    return repaired


def inspect_csv(fix: bool) -> int:
    dataframe = pd.read_csv(CSV_PATH)
    issue_count = 0
    text_columns = [
        column
        for column in dataframe.columns
        if pd.api.types.is_object_dtype(dataframe[column].dtype)
        or pd.api.types.is_string_dtype(dataframe[column].dtype)
    ]

    for column in dataframe.columns:
        if has_suspicious_text(column):
            issue_count += 1
            print(f"CSV column: {column!r}")

    for column in text_columns:
        mask = dataframe[column].astype(str).map(has_suspicious_text)
        for index, value in dataframe.loc[mask, column].items():
            issue_count += 1
            print(f"CSV row {index}, column {column!r}: {value!r}")

    if fix and issue_count:
        backup_path = CSV_PATH.with_suffix(".backup.csv")
        shutil.copy2(CSV_PATH, backup_path)
        dataframe.columns = [repair_recoverable_text(c) for c in dataframe.columns]
        for column in text_columns:
            dataframe[column] = dataframe[column].map(repair_recoverable_text)
        dataframe.to_csv(CSV_PATH, index=False, encoding="utf-8")
        print(f"CSV backup created: {backup_path}")

    return issue_count


def inspect_notebook(fix: bool) -> int:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    issue_count = 0

    for cell_number, cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source", []))
        if has_suspicious_text(source):
            issue_count += 1
            print(f"Notebook cell {cell_number} ({cell['cell_type']}): {source!r}")

    if fix and issue_count:
        backup_path = NOTEBOOK_PATH.with_suffix(".backup.ipynb")
        shutil.copy2(NOTEBOOK_PATH, backup_path)
        for cell in notebook["cells"]:
            cell["source"] = [
                repair_recoverable_text(line) for line in cell.get("source", [])
            ]
        NOTEBOOK_PATH.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"Notebook backup created: {backup_path}")

    return issue_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check project text for common encoding problems."
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Repair recoverable mojibake after creating backup files.",
    )
    args = parser.parse_args()

    issues = inspect_csv(args.fix) + inspect_notebook(args.fix)
    if issues == 0:
        print("No suspicious encoding markers found.")
    else:
        print(f"Found {issues} location(s) with suspicious text.")
        print(
            "Any remaining U+FFFD replacement characters require manual correction "
            "because the original character cannot be recovered automatically."
        )


if __name__ == "__main__":
    main()
