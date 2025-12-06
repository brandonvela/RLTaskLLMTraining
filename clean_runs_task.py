import csv
import math
import os
from typing import Any

TASK_PROMPT = """
You are an ML engineer preparing experiment results for analysis.

In the current working directory there is a CSV file called `raw_runs.csv`
containing results from many training runs. Your job is to clean this file and
produce a new CSV called `clean_runs.csv` that is ready to be plotted.

Use the provided Python execution tool to inspect and modify files as needed.
You only have access to the Python standard library; do NOT use external
libraries like pandas or numpy.

Requirements:

1. Read the file `raw_runs.csv`. Its columns are:

   - "Run ID"
   - "Status"
   - "Dataset"
   - "Val Accuracy"
   - "Epochs"
   - "Learning Rate"
   - "Notes"

2. Create a cleaned table that satisfies all of the following:

   a. Keep only rows where `Status` is exactly "completed".
   b. Drop rows where `Val Accuracy` is missing, NaN, or cannot be parsed as a float.
   c. Keep only runs with `Epochs >= 20` and `Val Accuracy >= 0.70`.
   d. If there are multiple rows with the same "Run ID", keep only the row with
      the highest `Val Accuracy` for that run and drop the others.
   e. Convert the column names to snake_case in the output:
      - "Run ID" -> "run_id"
      - "Status" -> "status"
      - "Dataset" -> "dataset"
      - "Val Accuracy" -> "val_acc"
      - "Epochs" -> "epochs"
      - "Learning Rate" -> "lr"
      - "Notes" -> "notes"
   f. Parse the learning rate as a numeric value so that the `lr` column in
      the output can be treated as a float, even if the original value was a
      string such as "1e-3".
   g. Sort the final rows by `val_acc` descending, then by `run_id` ascending.

3. Save the final cleaned dataset as a CSV file named `clean_runs.csv` in the
   current working directory. The file must contain a header row with the
   snake_case column names listed in requirement 2e.

Do NOT modify `raw_runs.csv`; only read from it. Create a new file
`clean_runs.csv` for your output.

Use the python_expression tool to do all file I/O and processing. When you are
completely finished and have written `clean_runs.csv`, call the `submit_answer`
tool with any short confirmation string (for example, "done"). Your submission
will be graded entirely by inspecting the contents of `clean_runs.csv`, not by
the text you send back.
""".strip()

ORIGINAL_COLUMNS = [
    "Run ID",
    "Status",
    "Dataset",
    "Val Accuracy",
    "Epochs",
    "Learning Rate",
    "Notes",
]

# What we expect in the cleaned CSV. The grader enforces this order exactly.
OUTPUT_COLUMNS = [
    "run_id",
    "status",
    "dataset",
    "val_acc",
    "epochs",
    "lr",
    "notes",
]

def reset_clean_runs_output(cleaned_csv_path: str = "clean_runs.csv") -> None:
    """
    Clear any leftover output before starting a fresh batch of runs.
    """
    if os.path.exists(cleaned_csv_path):
        os.remove(cleaned_csv_path)


def parse_float(value: str | None) -> float | None:
    """
    Anything non-numeric, NaN, or infinite comes back as None.
    """
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num

def parse_raw_row(raw_row: dict[str, str]) -> dict[str, Any] | None:
    """
    Apply all of the prompt's filtering rules to a single raw CSV row. If the row doesn't survive the filters, return None.
    """
    run_id = raw_row["Run ID"]
    status = raw_row["Status"]
    dataset = raw_row["Dataset"]
    notes = raw_row["Notes"]

    # Requirement 2a: must be exactly "completed".
    if status != "completed":
        return None

    # Requirements 2b + 2c: valid val_acc and >= 0.70.
    val_acc = parse_float(raw_row["Val Accuracy"])
    if val_acc is None or val_acc < 0.70:
        return None

    # Requirement 2c: epochs >= 20.
    epochs = int(raw_row["Epochs"]) if raw_row["Epochs"] else None
    if epochs is None or epochs < 20:
        return None

    # Requirement 2f: parse learning rate; if it's junk, lr can be None.
    lr = parse_float(raw_row["Learning Rate"])

    return {
        "run_id": run_id,
        "status": status,
        "dataset": dataset,
        "val_acc": val_acc,
        "epochs": epochs,
        "lr": lr,
        "notes": notes,
    }

def compute_expected_rows(raw_csv_path: str = "raw_runs.csv") -> list[dict[str, Any]]:
    """
    Build the cleaned table from raw_runs.csv according to TASK_PROMPT.
    """
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"{raw_csv_path} not found")

    # For each run_id we only keep the best row (highest val_acc) that survives all filters.
    best_row_by_run: dict[str, dict[str, Any]] = {}

    with open(raw_csv_path, newline="") as csv_file:
        csv_reader = csv.DictReader(csv_file)

        for raw_row in csv_reader:
            parsed_row = parse_raw_row(raw_row)
            if parsed_row is None:
                # Row got filtered out by one of the conditions above.
                continue

            run_id = parsed_row["run_id"]
            val_acc = parsed_row["val_acc"]

            best_so_far = best_row_by_run.get(run_id)
            if best_so_far is None or val_acc > best_so_far["val_acc"]:
                best_row_by_run[run_id] = parsed_row

    # At this point best_row_by_run contains at most one row per run_id.
    expected_rows = list(best_row_by_run.values())

    # Requirement 2g: sort by val_acc desc, then run_id asc.
    expected_rows.sort(key=lambda row: (-row["val_acc"], row["run_id"]))
    return expected_rows

def read_submitted_rows(cleaned_csv_path: str) -> list[dict[str, Any]] | None:
    """
    Read and normalize the model's clean_runs.csv output. Returns a list of parsed rows, or None if header or parsing fails.
    """
    with open(cleaned_csv_path, newline="") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        if csv_reader.fieldnames != OUTPUT_COLUMNS:
            # If the header is wrong, nothing else really matters.
            print("Unexpected columns:", csv_reader.fieldnames)
            return None

        rows: list[dict[str, Any]] = []
        try:
            for cleaned_row in csv_reader:
                rows.append(
                    {
                        "run_id": cleaned_row["run_id"],
                        "status": cleaned_row["status"],
                        "dataset": cleaned_row["dataset"],
                        "val_acc": float(cleaned_row["val_acc"]),
                        "epochs": int(cleaned_row["epochs"]),
                        "lr": float(cleaned_row["lr"]),
                        "notes": cleaned_row["notes"],
                    }
                )
        except Exception as e:
            # Typical failure mode: model writes "20.0" instead of "20" for epochs.
            print("Error parsing output row:", e)
            return None

    return rows

def rows_match(expected_rows: list[dict[str, Any]], submitted_rows: list[dict[str, Any]]) -> bool:
    """
    Compare expected vs submitted rows element-wise.
    """
    for expected, submitted in zip(expected_rows, submitted_rows, strict=True):
        # First check the string fields that should match exactly.
        for key in ["run_id", "status", "dataset", "notes"]:
            if expected[key] != submitted[key]:
                print(f"Mismatch in {key}: expected {expected[key]!r}, "f"got {submitted[key]!r}")
                return False

        # Epochs should be an exact integer match.
        if expected["epochs"] != submitted["epochs"]:
            print(f"Mismatch in epochs for run {expected['run_id']}: "f"expected {expected['epochs']}, got {submitted['epochs']}")
            return False

        for key in ["val_acc", "lr"]:
            if abs(expected[key] - submitted[key]) > 1e-6:
                print(f"Mismatch in {key} for run {expected['run_id']}: "f"expected {expected[key]}, got {submitted[key]}")
                return False

    return True

def grade_clean_runs(raw_csv_path: str = "raw_runs.csv", cleaned_csv_path: str = "clean_runs.csv") -> bool:
    """
    Returns True if the model's clean_runs.csv exactly matches the expected table.
    """
    if not os.path.exists(cleaned_csv_path):
        print("clean_runs.csv not found")
        return False

    expected_rows = compute_expected_rows(raw_csv_path)
    submitted_rows = read_submitted_rows(cleaned_csv_path)
    if submitted_rows is None:
        # Header or parsing already logged a reason.
        return False

    if len(submitted_rows) != len(expected_rows):
        print("Row count mismatch:", len(submitted_rows), "vs", len(expected_rows))
        return False

    return rows_match(expected_rows, submitted_rows)