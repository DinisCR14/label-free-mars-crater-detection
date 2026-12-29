"""Create and launch reproducible multi-seed detector experiments."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class RunSpec:
    """One reproducibility run and its assigned GPU."""

    run_id: str
    seed: int
    gpu: str


def generate_seeds(
    *,
    runs: int | None,
    master_seed: int | None,
    explicit_seeds: list[int] | None,
) -> list[int]:
    """Return unique run seeds from either an explicit list or a master seed."""
    if explicit_seeds is not None:
        if not explicit_seeds:
            raise ValueError("At least one explicit seed is required")
        if len(set(explicit_seeds)) != len(explicit_seeds):
            raise ValueError("Explicit run seeds must be unique")
        return explicit_seeds
    if runs is None or runs < 1:
        raise ValueError("--runs must be at least one when --seeds is omitted")
    if master_seed is None:
        raise ValueError("--master-seed is required when --seeds is omitted")
    return random.Random(master_seed).sample(range(1, 2**31), runs)


def build_run_specs(seeds: list[int], gpus: list[str]) -> list[RunSpec]:
    """Assign runs to GPUs in a deterministic round-robin order."""
    if not gpus:
        raise ValueError("At least one GPU is required")
    return [
        RunSpec(f"seed-{seed}", seed, gpus[index % len(gpus)])
        for index, seed in enumerate(seeds)
    ]


def _copy_initial_annotations(dataset_root: Path, run_root: Path) -> Path:
    annotation_root = dataset_root / "annotations"
    filenames = (
        "train_initial.json",
        "val_truegt.json",
        "test_truegt_clipped.json",
    )
    destination_root = run_root / "annotations"
    destination_root.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        source = annotation_root / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required annotation does not exist: {source}")
        shutil.copy2(source, destination_root / filename)
    return destination_root / "train_initial.json"


def _pipeline_command(
    *,
    repo_root: Path,
    dataset_root: Path,
    run_root: Path,
    annotations: Path,
    initial_weights: Path,
    standard_loss_config: Path,
    python_executable: str,
    seed: int,
    thresholds: str,
) -> list[str]:
    return [
        python_executable,
        str(repo_root / "scripts" / "run_training_pipeline.py"),
        "--dataset-root",
        str(dataset_root),
        "--initial-annotations",
        str(annotations),
        "--initial-weights",
        str(initial_weights),
        "--annotations-dir",
        str(run_root / "annotations"),
        "--output-root",
        str(run_root / "training"),
        "--standard-loss-config",
        str(standard_loss_config),
        "--thresholds",
        thresholds,
        "--num-gpus",
        "1",
        "--python-executable",
        python_executable,
        "--seed",
        str(seed),
    ]


def create_experiment(
    *,
    repo_root: Path,
    experiment_root: Path,
    dataset_root: Path,
    initial_weights: Path,
    standard_loss_config: Path,
    python_executable: str,
    seeds: list[int],
    gpus: list[str],
    thresholds: str,
    master_seed: int | None,
    dry_run: bool,
) -> dict[str, object]:
    """Persist experiment metadata and launch one scheduler per GPU."""
    experiment_root.mkdir(parents=True, exist_ok=True)
    metadata_path = experiment_root / "experiment.json"
    if metadata_path.exists():
        raise FileExistsError(
            f"Experiment already exists; choose a new root: {metadata_path}"
        )
    specs = build_run_specs(seeds, gpus)
    runs: list[dict[str, object]] = []
    for spec in specs:
        run_root = experiment_root / spec.run_id
        annotations = _copy_initial_annotations(dataset_root, run_root)
        command = _pipeline_command(
            repo_root=repo_root,
            dataset_root=dataset_root,
            run_root=run_root,
            annotations=annotations,
            initial_weights=initial_weights,
            standard_loss_config=standard_loss_config,
            python_executable=python_executable,
            seed=spec.seed,
            thresholds=thresholds,
        )
        log_path = run_root / "training.log"
        run_record = {
            "run_id": spec.run_id,
            "seed": spec.seed,
            "gpu": spec.gpu,
            "status": "planned",
            "command": command,
            "log": str(log_path),
            "status_file": str(run_root / "status.json"),
        }
        runs.append(run_record)

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "master_seed": master_seed,
        "dataset_root": str(dataset_root),
        "initial_weights": str(initial_weights),
        "standard_loss_config": str(standard_loss_config),
        "thresholds": thresholds,
        "runs": runs,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    if not dry_run:
        for gpu in sorted({spec.gpu for spec in specs}):
            screen_name = f"robust-{experiment_root.name}-gpu{gpu}"
            scheduler_log = experiment_root / f"scheduler-gpu{gpu}.log"
            subprocess.run(
                [
                    "screen",
                    "-dmS",
                    screen_name,
                    "-L",
                    "-Logfile",
                    str(scheduler_log),
                    python_executable,
                    str(repo_root / "scripts" / "run_robustness_experiment.py"),
                    "--worker",
                    "--experiment-root",
                    str(experiment_root),
                    "--gpu",
                    gpu,
                ],
                cwd=repo_root,
                check=True,
            )
        for run_record in runs:
            run_record["status"] = "queued"
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
    return metadata


def run_worker(experiment_root: Path, gpu: str) -> None:
    """Run one GPU's assigned jobs sequentially."""
    metadata_path = experiment_root / "experiment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    repo_root = Path(__file__).resolve().parents[1]
    for run_record in metadata["runs"]:
        if str(run_record["gpu"]) != gpu:
            continue
        status_path = Path(str(run_record["status_file"]))
        status_path.write_text(
            json.dumps({"status": "running", "run_id": run_record["run_id"]}) + "\n",
            encoding="utf-8",
        )
        try:
            run_root = Path(str(run_record["log"])).parent
            environment = {
                **dict(os.environ),
                "CUDA_VISIBLE_DEVICES": gpu,
                "CRATER_DATASET_ROOT": str(metadata["dataset_root"]),
                "CRATER_ANNOTATIONS_DIR": str(run_root / "annotations"),
                "CRATER_INITIAL_ANNOTATIONS": str(
                    run_root / "annotations" / "train_initial.json"
                ),
                "PYTHONPATH": str(repo_root / "third_party" / "CutLER"),
            }
            with Path(str(run_record["log"])).open("w", encoding="utf-8") as log:
                subprocess.run(
                    [str(value) for value in run_record["command"]],
                    cwd=repo_root,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except (OSError, subprocess.CalledProcessError) as error:
            status_path.write_text(
                json.dumps({"status": "failed", "error": str(error)}) + "\n",
                encoding="utf-8",
            )
            continue
        status_path.write_text(
            json.dumps({"status": "completed", "run_id": run_record["run_id"]})
            + "\n",
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu", help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--runs", type=int)
    group.add_argument("--seeds", help="Comma-separated explicit run seeds.")
    parser.add_argument("--master-seed", type=int)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--standard-loss-config", type=Path)
    parser.add_argument("--python-executable", default="python")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--thresholds", default="0.70,0.65,0.60")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if args.gpu is None or args.experiment_root is None:
            parser.error("--worker requires --experiment-root and --gpu")
        run_worker(args.experiment_root.resolve(), args.gpu)
        return
    if args.runs is None and args.seeds is None:
        parser.error("one of --runs or --seeds is required")
    if (
        args.dataset_root is None
        or args.initial_weights is None
        or args.standard_loss_config is None
    ):
        parser.error(
            "--dataset-root, --initial-weights, and --standard-loss-config are required"
        )

    explicit_seeds = (
        [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        if args.seeds is not None
        else None
    )
    try:
        seeds = generate_seeds(
            runs=args.runs,
            master_seed=args.master_seed,
            explicit_seeds=explicit_seeds,
        )
        metadata = create_experiment(
            repo_root=Path(__file__).resolve().parents[1],
            experiment_root=args.experiment_root.resolve(),
            dataset_root=args.dataset_root.resolve(),
            initial_weights=args.initial_weights.resolve(),
            standard_loss_config=args.standard_loss_config.resolve(),
            python_executable=args.python_executable,
            seeds=seeds,
            gpus=[value.strip() for value in args.gpus.split(",") if value.strip()],
            thresholds=args.thresholds,
            master_seed=args.master_seed,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
