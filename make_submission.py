"""Package verified CAMPP taxonomic probabilities as a six-file ZIP."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parent
TASKS = ("crc", "ghs", "ibd", "scz", "dm90", "dm7")
HEADER = ["sample_id", "prediction"]


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_sample_ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in (reader.fieldnames or ()):
            raise ValueError(f"{path}: missing sample_id column")
        sample_ids = [row["sample_id"] for row in reader]
    if not sample_ids or not all(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"{path}: test sample IDs must be nonempty and unique")
    return sample_ids


def submission_csv(task: str, data_dir: Path, results_dir: Path) -> tuple[bytes, int]:
    profile_dir = results_dir if task == "crc" else results_dir / task
    profile_dir = profile_dir / "taxonomic"
    train = data_dir / task / f"{task}_train.csv"
    test = data_dir / task / f"{task}_test.csv"
    report = json.loads((profile_dir / "metrics.json").read_text(encoding="utf-8"))
    if (report["task"], report["profile"], report["evaluation"]) != (task, "taxonomic", "campp_test"):
        raise ValueError(f"{profile_dir}: expected a CAMPP taxonomic run for {task}")
    for split, path in (("train", train), ("test", test)):
        if report[split]["file"] != path.name or report[split]["sha256"] != file_hash(path):
            raise ValueError(f"{path}: input differs from the recorded inference run")
    expected_ids = test_sample_ids(test)

    predictions = profile_dir / "campp_predictions.csv"
    with predictions.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError(f"{predictions}: expected the columns {', '.join(HEADER)}")
        rows = list(reader)
    for row in rows:
        if len(row) != 2:
            raise ValueError(f"{predictions}: each row must have two fields")
        probability = float(row[1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"{predictions}: expected probabilities between 0 and 1")
    if [row[0] for row in rows] != expected_ids or report["test"]["rows"] != len(expected_ids):
        raise ValueError(f"{predictions}: sample IDs must match the official test file in order")

    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
    return csv_text.getvalue().encode("utf-8"), len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT.parent / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT / "results" / "official")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "campp-exaone.zip")
    args = parser.parse_args()

    # Build the archive in memory so a failed validation never leaves a partial ZIP.
    archive = io.BytesIO()
    with ZipFile(archive, "w") as bundle:
        for task in TASKS:
            payload, count = submission_csv(task, args.data_dir, args.results_dir)
            member = ZipInfo(f"{task}.csv")  # Fixed timestamp for byte-identical rebuilds.
            bundle.writestr(member, payload, compress_type=ZIP_DEFLATED)
            print(f"{member.filename}  {count} predictions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(archive.getvalue())
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
