"""Build the external five-seed comparison package from frozen predictions.

This script never trains, selects checkpoints, or writes into an experiment
root. It consumes the stored validation/test reports and prediction JSONs and
writes publication tables, plots, and fixed-threshold image bootstrap results
to a separate output directory.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))

from tools.evaluation.evaluate_coco_bbox import (
    CUSTOM_AREA_RANGES,
    _run_evaluation,
    _with_bbox_areas,
)
from tools.evaluation.plot_bbox_diagnostics import (
    METRIC_ORDER,
    SIZE_ORDER,
    _annotations_by_image,
    evaluate_model,
)


SEEDS = tuple(range(5))
METRICS = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")
SIZE_METRICS = ("AP_small", "AP_medium", "AP_large")
BANDS = (
    ("lat_-70_-50", -70.0, -50.0),
    ("lat_-50_-30", -50.0, -30.0),
    ("lat_-30_-10", -30.0, -10.0),
    ("lat_-10_10", -10.0, 10.0),
    ("lat_10_30", 10.0, 30.0),
    ("lat_30_50", 30.0, 50.0),
    ("lat_50_70", 50.0, 70.0),
)
T_CRITICAL_95_DF4 = 2.776445105197798
LATITUDE_RE = re.compile(r"lat_(-?\d+(?:\.\d+)?)_")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def ci(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    half = T_CRITICAL_95_DF4 * std / math.sqrt(len(array)) if len(array) > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "values": [float(value) for value in array],
    }


def summarize_reports(report_paths: dict[str, Path]) -> dict[str, Any]:
    """Create per-seed, aggregate, and paired seed tables from report JSONs."""
    reports = {split: read_json(path) for split, path in report_paths.items()}
    result: dict[str, Any] = {
        "protocol": {
            "seeds": [f"seed-{seed}" for seed in SEEDS],
            "confidence_level": 0.95,
            "interval": "two-sided t interval across five independent seeds",
            "t_critical_df4": T_CRITICAL_95_DF4,
            "metrics": METRICS,
            "size_protocols": ["standard_coco", "custom_bbox_area"],
        },
        "splits": {},
    }
    for split, report in reports.items():
        per_seed: dict[str, Any] = {}
        for seed in SEEDS:
            key_candidates = (
                f"seed-{seed}",
                f"hybrid-seed-{seed}",
                f"Supervised-seed-{seed}",
                str(seed),
            )
            source = next(
                (report.get("models", {}).get(key) for key in key_candidates if key in report.get("models", {})),
                report.get("per_seed", {}).get(f"seed-{seed}", report.get("per_seed", {}).get(str(seed))),
            )
            if source is None:
                raise ValueError(f"Could not find seed {seed} in {report_paths[split]}")
            per_seed[f"seed-{seed}"] = {
                protocol: {metric: float(values[metric]) for metric in METRICS}
                for protocol, values in source.items()
                if protocol in ("standard_coco", "custom_bbox_area")
            }
        aggregate = {
            protocol: {
                metric: ci([per_seed[f"seed-{seed}"][protocol][metric] for seed in SEEDS])
                for metric in METRICS
            }
            for protocol in ("standard_coco", "custom_bbox_area")
        }
        result["splits"][split] = {
            "source_report": str(report_paths[split]),
            "per_seed": per_seed,
            "aggregate": aggregate,
        }

    paired: dict[str, Any] = {}
    for split in result["splits"]:
        hybrid = result["splits"][split]["per_seed"]
        supervised = result["splits"][split].get("supervised_per_seed")
        if supervised is None:
            continue
        paired[split] = {
            protocol: {
                metric: ci([
                    supervised[f"seed-{seed}"][protocol][metric]
                    - hybrid[f"seed-{seed}"][protocol][metric]
                    for seed in SEEDS
                ])
                for metric in METRICS
            }
            for protocol in ("standard_coco", "custom_bbox_area")
        }
    if paired:
        result["paired_supervised_minus_label_free"] = paired
    return result


def merge_method_reports(
    label_free_report: Path, supervised_report: Path, output: Path
) -> dict[str, Any]:
    """Combine two evaluator reports while preserving their source provenance."""
    lf = read_json(label_free_report)
    sup = read_json(supervised_report)
    combined: dict[str, Any] = {
        "protocol": {
            "label_free_report": str(label_free_report),
            "supervised_report": str(supervised_report),
            "confidence_level": 0.95,
            "interval": "two-sided t interval across five independent seeds",
            "t_critical_df4": T_CRITICAL_95_DF4,
        },
        "splits": {},
    }
    for split in ("validation", "test"):
        lf_split = lf["splits"][split]
        sup_split = sup["splits"][split]
        lf_split = copy.deepcopy(lf_split)
        lf_split["supervised_per_seed"] = sup_split["per_seed"]
        combined["splits"][split] = lf_split
    paired = {}
    for split, values in combined["splits"].items():
        paired[split] = {}
        for protocol in ("standard_coco", "custom_bbox_area"):
            paired[split][protocol] = {
                metric: ci([
                    values["supervised_per_seed"][f"seed-{seed}"][protocol][metric]
                    - values["per_seed"][f"seed-{seed}"][protocol][metric]
                    for seed in SEEDS
                ])
                for metric in METRICS
            }
    combined["paired_supervised_minus_label_free"] = paired
    write_json(output, combined)
    return combined


def prediction_document(gt: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": gt["images"],
        "annotations": predictions,
        "categories": gt.get("categories", [{"id": 1, "name": "crater"}]),
    }


def band_for_image(file_name: str) -> str | None:
    match = LATITUDE_RE.search(file_name)
    if not match:
        return None
    latitude = float(match.group(1))
    for name, lower, upper in BANDS:
        if lower <= latitude < upper:
            return name
    if latitude == 70:
        return "lat_50_70"
    return None


def subset_for_band(
    gt: dict[str, Any], predictions: list[dict[str, Any]], band: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    names = {name for name, _, _ in BANDS}
    if band not in names:
        raise ValueError(f"Unknown latitude band: {band}")
    image_ids = {
        int(image["id"])
        for image in gt["images"]
        if band_for_image(str(image["file_name"])) == band
    }
    subset_gt = copy.deepcopy(gt)
    subset_gt["images"] = [image for image in gt["images"] if int(image["id"]) in image_ids]
    subset_gt["annotations"] = [
        annotation for annotation in gt["annotations"] if int(annotation["image_id"]) in image_ids
    ]
    return subset_gt, [
        prediction for prediction in predictions if int(prediction["image_id"]) in image_ids
    ]


def latitude_metrics(
    gt_path: Path,
    prediction_paths: dict[str, list[Path]],
    output: Path,
    *,
    existing_label_free: Path | None = None,
    split_label: str = "validation",
) -> dict[str, Any]:
    gt = read_json(gt_path)
    result: dict[str, Any] = {
        "protocol": {
            "ground_truth": str(gt_path),
            "split": split_label,
            "latitude_bands": [name for name, _, _ in BANDS],
            "size_protocols": ["standard_coco", "custom_bbox_area"],
            "operating_point": {"score_threshold": 0.50, "iou": 0.50, "max_detections": 100},
        },
        "methods": {},
    }
    if existing_label_free is not None:
        existing = read_json(existing_label_free)
        result["methods"]["label_free_hybrid"] = {
            band: {
                "images": values["images"],
                "ground_truth_annotations": values["ground_truth_annotations"],
                "aggregate": {
                    "standard_coco": {
                        size: {
                            metric: {
                                "mean": float(values["coco"][source][metric]["mean"]),
                                "std": float(values["coco"][source][metric]["std"]),
                                "ci95_low": float(values["coco"][source][metric]["ci95"][0]),
                                "ci95_high": float(values["coco"][source][metric]["ci95"][1]),
                            }
                            for metric in ("AP", "AP50", "AP75", "AR100")
                        }
                        for size, source in (
                            ("all", "all"),
                            ("small", "small"),
                            ("medium", "medium"),
                            ("large", "large"),
                        )
                    },
                    "custom_bbox_area": {
                        size: {
                            metric: {
                                "mean": float(values["coco"][f"custom_{size}"][metric]["mean"]),
                                "std": float(values["coco"][f"custom_{size}"][metric]["std"]),
                                "ci95_low": float(values["coco"][f"custom_{size}"][metric]["ci95"][0]),
                                "ci95_high": float(values["coco"][f"custom_{size}"][metric]["ci95"][1]),
                            }
                            for metric in ("AP", "AP50", "AP75", "AR100")
                        }
                        for size in ("small", "medium", "large")
                    },
                },
            }
            for band, values in existing["bands"].items()
        }
    for method, paths in prediction_paths.items():
        if method == "label_free_hybrid" and existing_label_free is not None:
            continue
        method_bands: dict[str, Any] = {}
        for band, _, _ in BANDS:
            per_seed: dict[str, Any] = {}
            band_gt, _ = subset_for_band(gt, [], band)
            for seed, path in zip(SEEDS, paths):
                predictions = read_json(path)
                band_gt, band_predictions = subset_for_band(gt, predictions, band)
                if band_gt["annotations"] and band_predictions:
                    standard = _run_evaluation(
                        band_gt, prediction_document(band_gt, band_predictions)
                    )
                    custom = _run_evaluation(
                        _with_bbox_areas(band_gt),
                        _with_bbox_areas(
                            prediction_document(band_gt, band_predictions)
                        ),
                        area_ranges=CUSTOM_AREA_RANGES,
                    )
                    standard_values = standard.stats[[0, 1, 2, 8]]
                    custom_values = custom.stats[[0, 1, 2, 8]]
                else:
                    standard_values = custom_values = np.zeros(4)
                per_seed[f"seed-{seed}"] = {
                    "images": len(band_gt["images"]),
                    "ground_truth_annotations": len(band_gt["annotations"]),
                    "standard_coco": {
                        metric: float(value)
                        for metric, value in zip(
                            ("AP", "AP50", "AP75", "AR100"), standard_values
                        )
                    },
                    "custom_bbox_area": {
                        metric: float(value)
                        for metric, value in zip(
                            ("AP", "AP50", "AP75", "AR100"), custom_values
                        )
                    },
                    "operating": greedy_metrics(
                        band_gt["annotations"], band_predictions, score_threshold=0.50
                    ),
                }
            method_bands[band] = {
                "images": per_seed["seed-0"]["images"],
                "ground_truth_annotations": per_seed["seed-0"]["ground_truth_annotations"],
                "per_seed": per_seed,
                "aggregate": {
                    protocol: {
                        metric: ci([
                            per_seed[f"seed-{seed}"][protocol][metric]
                            for seed in SEEDS
                        ])
                        for metric in ("AP", "AP50", "AP75", "AR100")
                    }
                    for protocol in ("standard_coco", "custom_bbox_area")
                },
                "operating_mean": {
                    metric: ci([per_seed[f"seed-{seed}"]["operating"][metric] for seed in SEEDS])
                    for metric in ("precision", "recall", "f1")
                },
            }
        result["methods"][method] = method_bands
    write_json(output, result)
    return result


def bbox_iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    ax, ay, aw, ah = map(float, first["bbox"])
    bx, by, bw, bh = map(float, second["bbox"])
    intersection = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0.0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def greedy_metrics(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    score_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, float]:
    gt_by_image: dict[int, list[dict[str, Any]]] = {}
    pred_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in ground_truth:
        gt_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
    for prediction in predictions:
        if float(prediction.get("score", 0.0)) >= score_threshold:
            pred_by_image.setdefault(int(prediction["image_id"]), []).append(prediction)
    tp = fp = fn = 0
    for image_id in set(gt_by_image) | set(pred_by_image):
        gt_images = gt_by_image.get(image_id, [])
        used: set[int] = set()
        for prediction in sorted(pred_by_image.get(image_id, []), key=lambda item: -float(item["score"]))[:100]:
            candidates = [
                (index, bbox_iou(prediction, annotation))
                for index, annotation in enumerate(gt_images)
                if index not in used
            ]
            if candidates and max(candidates, key=lambda value: value[1])[1] >= iou_threshold:
                used.add(max(candidates, key=lambda value: value[1])[0])
                tp += 1
            else:
                fp += 1
        fn += len(gt_images) - len(used)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "predictions": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def bootstrap_operating(
    gt_path: Path,
    label_free_paths: list[Path],
    supervised_paths: list[Path],
    output: Path,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap whole validation images, paired across methods and seeds."""
    gt = read_json(gt_path)
    image_ids = [int(image["id"]) for image in gt["images"]]
    gt_by_image = {image_id: [] for image_id in image_ids}
    for annotation in gt["annotations"]:
        gt_by_image[int(annotation["image_id"])].append(annotation)
    all_predictions = {}
    for method, paths in (("label_free", label_free_paths), ("supervised", supervised_paths)):
        all_predictions[method] = []
        for path in paths:
            grouped = {image_id: [] for image_id in image_ids}
            for prediction in read_json(path):
                grouped.setdefault(int(prediction["image_id"]), []).append(prediction)
            all_predictions[method].append(grouped)
    image_counts = {}
    for method in ("label_free", "supervised"):
        image_counts[method] = []
        for seed_index in range(5):
            image_counts[method].append({
                image_id: greedy_metrics(
                    gt_by_image[image_id],
                    all_predictions[method][seed_index].get(image_id, []),
                    score_threshold=0.50,
                )
                for image_id in image_ids
            })
    rng = np.random.default_rng(seed)
    values = {"label_free": [], "supervised": [], "supervised_minus_label_free": []}
    for _ in range(replicates):
        sampled = rng.choice(image_ids, size=len(image_ids), replace=True)
        scores: dict[str, float] = {}
        for method in ("label_free", "supervised"):
            seed_scores = []
            for seed_index in range(5):
                counts = {
                    key: sum(image_counts[method][seed_index][image_id][key] for image_id in sampled)
                    for key in ("tp", "fp", "fn")
                }
                precision = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
                recall = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
                seed_scores.append(
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0.0
                )
            scores[method] = float(np.mean(seed_scores))
            values[method].append(scores[method])
        values["supervised_minus_label_free"].append(
            scores["supervised"] - scores["label_free"]
        )
    report = {
        "protocol": {
            "unit": "validation image/tile",
            "resampling": "paired bootstrap with replacement; same sampled image IDs for both methods",
            "within_image_correlation": "preserved by resampling complete images and all their reference/prediction boxes",
            "metric": "mean across five seeds of greedy bbox F1 at score >= 0.50 and IoU >= 0.50",
            "replicates": replicates,
            "random_seed": seed,
            "not_used_for": ["threshold tuning", "checkpoint selection", "method selection"],
        },
        "results": {
            name: {
                "mean": float(np.mean(series)),
                "ci95_percentile": [
                    float(np.percentile(series, 2.5)),
                    float(np.percentile(series, 97.5)),
                ],
            }
            for name, series in values.items()
        },
    }
    write_json(output, report)
    return report


def plot_curves(
    gt_path: Path,
    prediction_paths: dict[str, list[Path]],
    output_dir: Path,
) -> None:
    """Plot seed-averaged COCO AP-IoU and precision-recall curves."""
    gt = read_json(gt_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    ap_curves: dict[str, list[np.ndarray]] = {}
    pr_curves: dict[str, list[np.ndarray]] = {}
    recall = None
    iou = None
    for method, paths in prediction_paths.items():
        ap_curves[method] = []
        pr_curves[method] = []
        for path in paths:
            predictions = prediction_document(gt, read_json(path))
            evaluator = _run_evaluation(gt, predictions)
            precision = evaluator.eval["precision"][:, :, 0, 0, 2]
            ap_curves[method].append(
                np.asarray([
                    row[row > -1].mean() if np.any(row > -1) else 0.0
                    for row in precision
                ])
            )
            pr_curves[method].append(evaluator.eval["precision"][5, :, 0, 0, 2])
            recall = np.asarray(evaluator.params.recThrs)
            iou = np.asarray(evaluator.params.iouThrs)
    colors = {"label_free": "#2563eb", "supervised": "#dc2626"}
    labels = {"label_free": "Label-free", "supervised": "Supervised"}
    ap_curves = {"label_free": ap_curves.pop("label_free_hybrid"), **ap_curves}
    pr_curves = {"label_free": pr_curves.pop("label_free_hybrid"), **pr_curves}
    figure, axis = plt.subplots(figsize=(8, 5))
    for method, curves in ap_curves.items():
        array = np.vstack(curves)
        mean, low, high = array.mean(axis=0), array.min(axis=0), array.max(axis=0)
        axis.plot(iou, mean, linewidth=2.5, color=colors[method], label=f"{labels[method]} five-seed mean")
        axis.fill_between(iou, low, high, color=colors[method], alpha=0.15, label=f"{labels[method]} seed range")
    axis.set_xlabel("IoU threshold")
    axis.set_ylabel("AP")
    axis.set_ylim(0, 0.8)
    axis.set_title("AP versus IoU (validation)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "ap_vs_iou_five_seed.png", dpi=250)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for method, curves in pr_curves.items():
        array = np.vstack(curves)
        axis.plot(recall, array.mean(axis=0), linewidth=2.5, color=colors[method], label=f"{labels[method]} five-seed mean")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    axis.set_title("Precision-recall at IoU 0.50 (validation)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall_five_seed.png", dpi=250)
    plt.close(figure)


def plot_greedy_iou_curves(
    gt_path: Path,
    prediction_paths: dict[str, list[Path]],
    output_dir: Path,
) -> None:
    """Plot seed-aware greedy precision, recall, and F1 versus IoU."""
    gt = read_json(gt_path)
    grouped_ground_truth = _annotations_by_image(gt)
    thresholds = [float(value) for value in np.arange(0.1, 1.0, 0.1)]
    evaluated: dict[str, dict[str, list[dict[str, list[float]]]]] = {}
    for method, paths in prediction_paths.items():
        evaluated[method] = {"all": [], **{size: [] for size in SIZE_ORDER}}
        for path in paths:
            grouped_predictions = _annotations_by_image(
                {"annotations": read_json(path)}
            )
            for size in ("all", *SIZE_ORDER):
                evaluated[method][size].append(
                    evaluate_model(
                        grouped_ground_truth,
                        grouped_predictions,
                        thresholds,
                        size=None if size == "all" else size,
                    )
                )

    colors = {"label_free": "#2563eb", "supervised": "#dc2626"}
    labels = {"label_free": "Label-free", "supervised": "Supervised"}
    output_dir.mkdir(parents=True, exist_ok=True)
    for sizes, filename, title in (
        (("all",), "greedy_bbox_metrics_all_five_seed.png", "All detections"),
        (
            SIZE_ORDER,
            "greedy_bbox_metrics_by_size_five_seed.png",
            "By ground-truth crater size",
        ),
    ):
        figure, axes = plt.subplots(
            len(sizes),
            len(METRIC_ORDER),
            squeeze=False,
            figsize=(15, 4 * len(sizes)),
        )
        for row, size in enumerate(sizes):
            for column, metric in enumerate(METRIC_ORDER):
                axis = axes[row, column]
                for method, method_values in evaluated.items():
                    values = np.asarray(
                        [seed_values[metric] for seed_values in method_values[size]]
                    )
                    for seed_values in values:
                        axis.plot(
                            thresholds,
                            seed_values,
                            color=colors[method],
                            alpha=0.2,
                            linewidth=1,
                        )
                    mean = values.mean(axis=0)
                    standard_error = values.std(axis=0, ddof=1) / math.sqrt(len(SEEDS))
                    half_width = T_CRITICAL_95_DF4 * standard_error
                    axis.plot(
                        thresholds,
                        mean,
                        color=colors[method],
                        linewidth=2.5,
                        label=f"{labels[method]} five-seed mean",
                    )
                    axis.fill_between(
                        thresholds,
                        mean - half_width,
                        mean + half_width,
                        color=colors[method],
                        alpha=0.12,
                        label=f"{labels[method]} 95% CI",
                    )
                axis.set_title(f"{metric.title()} ({size})")
                axis.set_xlabel("IoU threshold")
                axis.set_ylabel(metric.title())
                axis.set_ylim(0, 1.05)
                axis.grid(True, alpha=0.3)
                axis.legend()
        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=250)
        plt.close(figure)


def plot_latitude(
    latitude: dict[str, Any],
    output_dir: Path,
    *,
    split_label: str = "Validation",
    filename_prefix: str = "latitude",
) -> None:
    """Plot latitude-band AP and fixed operating-point metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bands = [name for name, _, _ in BANDS]
    labels = [name.removeprefix("lat_").replace("_", " to ") for name in bands]
    colors = {"label_free": "#2563eb", "supervised": "#dc2626"}
    names = {"label_free": "Label-free", "supervised": "Supervised"}
    if "label_free_hybrid" in latitude["methods"]:
        latitude["methods"]["label_free"] = latitude["methods"].pop("label_free_hybrid")
    for metric, filename, title in (
        ("AP", f"{filename_prefix}_ap_ci.png", f"{split_label} AP by latitude band"),
        ("AP50", f"{filename_prefix}_ap50_ci.png", f"{split_label} AP50 by latitude band"),
    ):
        figure, axis = plt.subplots(figsize=(11, 5))
        x = np.arange(len(bands))
        for method in latitude["methods"]:
            values = []
            for band in bands:
                standard = latitude["methods"][method][band]["aggregate"]["standard_coco"]
                values.append(standard["all"][metric] if "all" in standard else standard[metric])
            mean = np.array([item["mean"] for item in values])
            low = np.array([item["ci95_low"] for item in values])
            high = np.array([item["ci95_high"] for item in values])
            axis.plot(x, mean, "o-", color=colors[method], label=f"{names[method]} mean")
            axis.fill_between(x, low, high, color=colors[method], alpha=0.15, label=f"{names[method]} 95% CI")
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.set_ylim(0, 0.8)
        axis.set_ylabel(metric)
        axis.set_title(title)
        axis.grid(alpha=0.3)
        axis.legend(ncol=2)
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=250)
        plt.close(figure)


def plot_summary(comparison: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = comparison["splits"]["validation"]
    test = comparison["splits"]["test"]
    colors = {"label_free": "#2563eb", "supervised": "#dc2626"}

    def grouped(metric_names: tuple[str, ...], protocol: str, filename: str, title: str) -> None:
        x = np.arange(len(metric_names))
        width = 0.36
        figure, axis = plt.subplots(figsize=(10, 5))
        for offset, (method, key) in enumerate((("Label-free", "per_seed"), ("Supervised", "supervised_per_seed"))):
            values = [validation[key][f"seed-{seed}"][protocol][metric] for metric in metric_names for seed in []]
            means = [
                np.mean([validation[key][f"seed-{seed}"][protocol][metric] for seed in SEEDS])
                for metric in metric_names
            ]
            lows = [
                ci([validation[key][f"seed-{seed}"][protocol][metric] for seed in SEEDS])["ci95_low"]
                for metric in metric_names
            ]
            highs = [
                ci([validation[key][f"seed-{seed}"][protocol][metric] for seed in SEEDS])["ci95_high"]
                for metric in metric_names
            ]
            axis.bar(x + (offset - 0.5) * width, means, width, label=f"{method} mean (95% CI)", color=colors["label_free" if offset == 0 else "supervised"], yerr=[np.array(means) - lows, np.array(highs) - means], capsize=4)
        axis.set_xticks(x, metric_names)
        axis.set_ylim(0, 0.8)
        axis.set_ylabel("AP")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=250)
        plt.close(figure)

    grouped(("AP", "AP50", "AP75"), "standard_coco", "overall_ap_ci.png", "Validation comparison: five-seed means and 95% t intervals")
    grouped(SIZE_METRICS, "standard_coco", "standard_coco_size_ap_ci.png", "Validation standard COCO size AP")
    grouped(SIZE_METRICS, "custom_bbox_area", "custom_crater_area_ap_ci.png", "Validation custom crater-area size AP")

    figure, axis = plt.subplots(figsize=(10, 5))
    for method, key, color in (("Label-free", "per_seed", colors["label_free"]), ("Supervised", "supervised_per_seed", colors["supervised"])):
        for seed in SEEDS:
            axis.plot(METRICS, [validation[key][f"seed-{seed}"]["standard_coco"][metric] for metric in METRICS], "o-", alpha=0.35, color=color, label=f"{method} seed {seed}" if seed == 0 else None)
        means = [np.mean([validation[key][f"seed-{seed}"]["standard_coco"][metric] for seed in SEEDS]) for metric in METRICS]
        axis.plot(METRICS, means, "o-", linewidth=3, color=color, label=f"{method} five-seed mean")
    axis.set_ylim(0, 0.8)
    axis.set_ylabel("AP")
    axis.set_title("Per-seed robustness (validation)")
    axis.grid(alpha=0.3)
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / "per_seed_robustness.png", dpi=250)
    plt.close(figure)

    differences = comparison["paired_supervised_minus_label_free"]["validation"]["standard_coco"]
    figure, axis = plt.subplots(figsize=(9, 5))
    for metric in ("AP", "AP50", "AP75"):
        axis.plot(SEEDS, [differences[metric]["values"][seed] for seed in SEEDS], "o-", label=metric)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(SEEDS, [f"seed-{seed}" for seed in SEEDS])
    axis.set_ylabel("Supervised minus label-free AP")
    axis.set_title("Paired per-seed differences (validation)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "paired_seed_differences.png", dpi=250)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-free-root", type=Path, required=True)
    parser.add_argument("--supervised-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    lf = args.label_free_root
    sup = args.supervised_root
    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)

    lf_val = lf / "metrics-val-by-seed" / "coco_bbox_metrics.json"
    lf_test = lf / "metrics-test-combined" / "coco_bbox_metrics.json"
    sup_val = sup / "metrics-val" / "coco_bbox_metrics.json"
    sup_test = sup / "metrics-test" / "coco_bbox_metrics.json"
    lf_summary = output / "label_free_summary.json"
    sup_summary = output / "supervised_summary.json"
    write_json(lf_summary, summarize_reports({"validation": lf_val, "test": lf_test}))
    write_json(sup_summary, summarize_reports({"validation": sup_val, "test": sup_test}))
    comparison = merge_method_reports(lf_summary, sup_summary, output / "unified_comparison.json")
    plot_summary(comparison, output / "plots")

    gt = lf / "seed-0" / "annotations" / "val_truegt.json"
    lf_val_predictions = [lf / f"seed-{seed}" / "validation-inference" / "inference" / "coco_instances_results.json" for seed in SEEDS]
    sup_val_predictions = [sup / f"seed-{seed}" / "validation-inference" / "inference" / "coco_instances_results.json" for seed in SEEDS]
    latitude_metrics(
        gt,
        {"supervised": sup_val_predictions},
        output / "latitude_validation_comparison.json",
        existing_label_free=lf
        / "latitude-operating-metrics"
        / "latitude-operating-aggregate.json",
    )
    latitude_report = read_json(output / "latitude_validation_comparison.json")
    plot_latitude(latitude_report, output / "plots")
    test_gt = lf / "seed-0" / "annotations" / "test_truegt_clipped.json"
    lf_test_predictions = [lf / f"seed-{seed}" / "test-inference" / "inference" / "coco_instances_results.json" for seed in SEEDS]
    sup_test_predictions = [sup / f"seed-{seed}" / "test-inference" / "inference" / "coco_instances_results.json" for seed in SEEDS]
    latitude_metrics(
        test_gt,
        {"label_free": lf_test_predictions, "supervised": sup_test_predictions},
        output / "latitude_test_comparison.json",
        split_label="locked_test",
    )
    test_latitude_report = read_json(output / "latitude_test_comparison.json")
    plot_latitude(
        test_latitude_report,
        output / "plots",
        split_label="Locked-test",
        filename_prefix="latitude_test",
    )
    plot_curves(
        gt,
        {"label_free": lf_val_predictions, "supervised": sup_val_predictions},
        output / "plots",
    )
    plot_greedy_iou_curves(
        gt,
        {"label_free": lf_val_predictions, "supervised": sup_val_predictions},
        output / "plots",
    )
    bootstrap_operating(
        gt,
        lf_val_predictions,
        sup_val_predictions,
        output / "bootstrap_validation_f1.json",
        replicates=args.bootstrap_replicates,
        seed=20261229,
    )
    print(output)


if __name__ == "__main__":
    main()
