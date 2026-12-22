"""Run the pretrained EXAONE classifier against CAMPP profiles on CPU."""

import argparse
import csv
import hashlib
import json
import os
import platform
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from exaonetabular import EXAONETabularClassifier, released_manifest
from sklearn.feature_selection import f_classif
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
WEIGHTS_REVISION = "cc9242c2aaec27ebe0aea5cf6016260bd4e976a3"
WEIGHTS_SHA256 = "2aa723e024e5c56c778d6c79cc3cee7675d1b6a03c06fa08c80e620e228b224d"
MODEL_SEED = 0
METADATA = ("sample_id", "subject_id", "study_id")
TASKS = ("crc", "dm7", "dm90", "ghs", "ibd", "scz")
PROFILES = {"taxonomic": "", "pathways": "_pathways"}


@dataclass
class Profile:
    features: list[str]
    values: np.ndarray
    metadata: list[dict[str, str]]
    labels: np.ndarray | None


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_profile(path: Path) -> Profile:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader, [])
        if "sample_id" not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: expected unique column names including sample_id")
        feature_indices = [i for i, field in enumerate(fields) if field not in (*METADATA, "label")]
        metadata_indices = {name: fields.index(name) for name in METADATA if name in fields}
        label_index = fields.index("label") if "label" in fields else None
        rows = []
        metadata = []
        targets = []
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(fields):
                raise ValueError(f"{path}:{line}: row width must match the header")
            try:
                rows.append(np.array([row[i] for i in feature_indices], dtype=np.float64))
            except ValueError as error:
                raise ValueError(f"{path}:{line}: abundance features must be numeric") from error
            metadata.append({name: row[metadata_indices[name]] if name in metadata_indices else ""
                             for name in METADATA})
            if label_index is not None:
                label = row[label_index]
                if label not in ("0", "1"):
                    raise ValueError(f"{path}:{line}: labels must be 0 or 1")
                targets.append(int(label))

    if not rows or not feature_indices:
        raise ValueError(f"{path}: expected profile rows and numeric feature columns")
    values = np.stack(rows)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{path}: abundances must be finite and nonnegative")
    sample_ids = [row["sample_id"] for row in metadata]
    if not all(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"{path}: sample IDs must be nonempty and unique")
    return Profile(
        [fields[i] for i in feature_indices], values, metadata,
        np.array(targets) if label_index is not None else None,
    )


def select_features(values: np.ndarray, labels: np.ndarray, limit: int) -> np.ndarray:
    # Rank abundance features using the labeled context only. Log scaling
    # reduces the influence of extreme abundances on the ANOVA F statistic.
    variable = np.flatnonzero(np.ptp(values, axis=0) > 0)
    if not variable.size:
        raise ValueError("The context must contain at least one variable feature")
    scores, _ = f_classif(np.log1p(10_000 * values[:, variable]), labels)
    return variable[np.argsort(-scores, kind="stable")[:limit]]


def scores(labels: np.ndarray, probability: np.ndarray, predicted: np.ndarray) -> dict:
    result = {"rows": len(labels), "positive_rows": int(labels.sum())}
    if np.unique(labels).size == 2:
        result.update(
            roc_auc=roc_auc_score(labels, probability),
            average_precision=average_precision_score(labels, probability),
            balanced_accuracy=balanced_accuracy_score(labels, predicted),
        )
    return result


def run_profile(task: str, kind: str, classifier: EXAONETabularClassifier, args: argparse.Namespace) -> None:
    suffix = PROFILES[kind]
    data_dir = args.data_dir or PROJECT_DIR.parent / "data" / task
    train_path = data_dir / f"{task}_train{suffix}.csv"
    test_path = args.test_csv or data_dir / f"{task}_test{suffix}.csv"
    train = read_profile(train_path)
    if train.labels is None or np.unique(train.labels).size != 2:
        raise ValueError("The training CSV must contain both classes in its label column")
    if len(train.labels) > classifier.manifest.runtime.support_row_limit:
        raise ValueError("The checkpoint's context limit is smaller than the training set")

    started = perf_counter()
    selected = select_features(train.values, train.labels, args.features)
    feature_names = [train.features[index] for index in selected]
    classifier.fit(
        train.values[:, selected],
        train.labels,
        categorical_mask=np.zeros(len(selected), dtype=bool),
    )

    query = read_profile(test_path)
    context_samples = {sample for row in train.metadata for sample in row["sample_id"].split(";")}
    context_subjects = {row["subject_id"] for row in train.metadata if row["subject_id"]}
    if any(
        context_samples.intersection(row["sample_id"].split(";"))
        or row["subject_id"] in context_subjects
        for row in query.metadata
    ):
        raise ValueError("A query sample or subject is already present in the labeled context")

    query_columns = {name: index for index, name in enumerate(query.features)}
    missing_columns = [name for name in feature_names if name not in query_columns]
    if missing_columns:
        raise ValueError(f"The query is missing {len(missing_columns)} features, including {missing_columns[0]}")
    query_values = query.values[:, [query_columns[name] for name in feature_names]]
    print(f"{task} {kind}: {len(train.labels)} training rows, {len(query_values)} test rows, "
          f"{len(selected)} of {len(train.features)} features", flush=True)
    proba = classifier.predict_proba(query_values)
    positive = proba[:, np.flatnonzero(classifier.classes_ == 1).item()]
    predicted = classifier.classes_[proba.argmax(axis=1)]

    report = {
        "evaluation": "external_csv" if args.test_csv else "campp_test",
        "task": task,
        "profile": kind,
        "train": {"file": train_path.name, "sha256": sha256(train_path), "rows": len(train.labels)},
        "test": {"file": test_path.name, "sha256": sha256(test_path), "rows": len(query_values)},
        "context_studies": sorted({row["study_id"] for row in train.metadata if row["study_id"]}),
        "available_features": len(train.features),
        "feature_limit": args.features,
        "selected_features": feature_names,
        "weights_revision": WEIGHTS_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "device": "cpu",
        "compute_dtype": "float32",
        "seed": MODEL_SEED,
        "ensemble_count": args.ensemble_count,
        "threads": args.threads,
        "query_batch_limit": classifier.manifest.runtime.query_batch_limit,
        "environment": {
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "exaonetabular": version("exaonetabular"),
            "numpy": np.__version__,
            "scikit-learn": version("scikit-learn"),
            "torch": str(torch.__version__),
            "uv_lock_sha256": sha256(PROJECT_DIR / "uv.lock"),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    if query.labels is not None:
        query_studies = np.array([row["study_id"] for row in query.metadata])
        report["overall"] = scores(query.labels, positive, predicted)
        report["by_study"] = {}
        for study in sorted(set(query_studies) - {""}):
            mask = query_studies == study
            report["by_study"][study] = scores(query.labels[mask], positive[mask], predicted[mask])
        if "roc_auc" in report["overall"]:
            print(f"{task} {kind}: ROC AUC {report['overall']['roc_auc']:.4f}", flush=True)

    task_output = args.output_dir if task == "crc" else args.output_dir / task
    destination = task_output / kind
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        header = [*METADATA, "probability_label_1", "prediction"]
        writer.writerow(header + (["label"] if query.labels is not None else []))
        for index, (row, probability, prediction) in enumerate(zip(query.metadata, positive, predicted)):
            record = [*(row[name] for name in METADATA), probability, prediction]
            writer.writerow(record + ([query.labels[index]] if query.labels is not None else []))
    with (destination / "campp_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "prediction"])
        writer.writerows((row["sample_id"], probability) for row, probability in zip(query.metadata, positive))
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{task} {kind}: wrote {destination} in {perf_counter() - started:.2f} seconds", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", choices=TASKS, default=["crc"])
    parser.add_argument("--dataset", choices=("both", *PROFILES), default="both")
    parser.add_argument("--data-dir", type=Path, help="Override the input directory for a single task")
    parser.add_argument("--test-csv", type=Path, help="External query CSV for a single profile type")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "official")
    parser.add_argument(
        "--weights", type=Path, default=os.environ.get("EXAONETABULAR_CLASSIFIER_WEIGHTS"),
        help="Path to a local copy of the pinned classifier checkpoint",
    )
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--ensemble-count", type=int, default=2)
    parser.add_argument("--query-batch-limit", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.test_csv and args.dataset == "both":
        parser.error("--test-csv requires --dataset taxonomic or --dataset pathways")
    if len(args.task) > 1 and (args.data_dir or args.test_csv):
        parser.error("--data-dir and --test-csv require a single task")
    if not 1 <= args.features <= 100 or min(args.threads, args.ensemble_count, args.query_batch_limit) < 1:
        parser.error("--features must be 1 to 100, and threads, ensemble count and query batch limit must be positive")
    if args.weights and (not args.weights.is_file() or sha256(args.weights) != WEIGHTS_SHA256):
        parser.error("--weights must point to a local copy of the pinned classifier checkpoint")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    print("Loading EXAONE-Tabular on CPU (float32)", flush=True)
    manifest = released_manifest("classification")
    manifest = replace(
        manifest,
        checkpoint_sha256=WEIGHTS_SHA256,
        runtime=replace(manifest.runtime, query_batch_limit=args.query_batch_limit),
    )
    classifier = EXAONETabularClassifier.from_pretrained(
        weights=str(args.weights.resolve()) if args.weights else None,
        manifest=manifest,
        device="cpu",
        compute_dtype="float32",
        ensemble_count=args.ensemble_count,
        seed=MODEL_SEED,
        revision=WEIGHTS_REVISION,
        cache_dir=str(PROJECT_DIR / ".cache" / "huggingface" / "hub"),
    )
    for task in dict.fromkeys(args.task):
        for kind in PROFILES if args.dataset == "both" else (args.dataset,):
            run_profile(task, kind, classifier, args)
