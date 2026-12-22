#!/usr/bin/env python3
"""Generate the four report charts for HomeWork_5.

Expected input files (relative to the project root):
    reports/drift_report.json
    reports/ab_test_report.json

Output files are written to:
    reports/01_data_drift_psi.png
    reports/02_model_metrics_comparison.png
    reports/03_confusion_matrices.png
    reports/04_business_metrics.png

Run from the project root:
    python generate_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DRIFT_REPORT = REPORTS_DIR / "drift_report.json"
AB_REPORT = REPORTS_DIR / "ab_test_report.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}\n"
            "Run the drift monitor and offline A/B evaluation first."
        )
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def require_number(mapping: dict[str, Any], key: str, context: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Missing or invalid numeric field '{key}' in {context}")
    return float(value)


def save_psi_chart(drift: dict[str, Any], output_path: Path) -> None:
    features = drift.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("'features' is missing or empty in drift_report.json")

    threshold = require_number(drift, "threshold", "drift_report.json")
    rows = []
    for feature_name, details in features.items():
        if not isinstance(details, dict):
            continue
        psi = require_number(details, "psi", f"drift feature '{feature_name}'")
        rows.append((str(feature_name), psi))

    rows.sort(key=lambda item: item[1], reverse=True)
    names = [item[0] for item in rows]
    values = [item[1] for item in rows]

    fig_height = max(7.0, 0.36 * len(names) + 1.8)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    y_positions = np.arange(len(names))
    bars = ax.barh(y_positions, values)
    ax.set_yticks(y_positions, labels=names)
    ax.invert_yaxis()
    ax.axvline(
        threshold,
        linestyle="--",
        linewidth=1.8,
        label=f"Порог PSI = {threshold:.2f}",
    )
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Data Drift: PSI по признакам")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")

    max_value = max(values + [threshold])
    ax.set_xlim(0, max_value * 1.18 if max_value else 1)
    label_offset = max_value * 0.012 if max_value else 0.01
    for bar, value in zip(bars, values):
        ax.text(
            value + label_offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            fontsize=8,
        )

    detected = drift.get("drift_detected")
    status = "Drift обнаружен" if detected else "Drift не обнаружен"
    max_psi = drift.get("max_psi")
    fig.text(
        0.5,
        0.015,
        f"Статус: {status}    |    Максимальный PSI: {max_psi}",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def get_model_reports(ab: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    models = ab.get("models")
    if not isinstance(models, dict):
        raise ValueError("'models' is missing in ab_test_report.json")

    model_a = models.get("A_CatBoost_baseline")
    model_b = models.get("B_PyCaret_candidate")
    if not isinstance(model_a, dict) or not isinstance(model_b, dict):
        raise ValueError(
            "Expected models 'A_CatBoost_baseline' and 'B_PyCaret_candidate' "
            "in ab_test_report.json"
        )
    return model_a, model_b


def save_metric_comparison(
    model_a: dict[str, Any], model_b: dict[str, Any], output_path: Path
) -> None:
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    values_a = [require_number(model_a, key, "Model A") for key in metric_keys]
    values_b = [require_number(model_b, key, "Model B") for key in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars_a = ax.bar(x - width / 2, values_a, width, label="Model A — CatBoost")
    bars_b = ax.bar(x + width / 2, values_b, width, label="Model B — LightGBM")
    ax.set_xticks(x, labels=metric_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение качества моделей A и B")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(bars_a, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(bars_b, fmt="%.3f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def confusion_values(model: dict[str, Any], name: str) -> np.ndarray:
    matrix = model.get("confusion_matrix")
    if not isinstance(matrix, dict):
        raise ValueError(f"'confusion_matrix' missing for {name}")
    keys = ("tn", "fp", "fn", "tp")
    vals = [require_number(matrix, key, f"{name}.confusion_matrix") for key in keys]
    return np.array([[vals[0], vals[1]], [vals[2], vals[3]]], dtype=int)


def save_confusion_matrices(
    model_a: dict[str, Any], model_b: dict[str, Any], output_path: Path
) -> None:
    matrices = [
        ("Model A — CatBoost", confusion_values(model_a, "Model A")),
        ("Model B — LightGBM", confusion_values(model_b, "Model B")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

    for ax, (title, matrix) in zip(axes, matrices):
        image = ax.imshow(matrix)
        ax.set_title(title)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Фактический класс")
        ax.set_xticks([0, 1], labels=["Good (0)", "Bad (1)"])
        ax.set_yticks([0, 1], labels=["Good (0)", "Bad (1)"])
        ax.set_aspect("equal")
        cutoff = matrix.max() / 2 if matrix.size else 0
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    str(matrix[row, col]),
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="black" if matrix[row, col] > cutoff else "white",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrix: фактический класс и предсказание", y=1.02)
    fig.text(
        0.5,
        0.01,
        "Строки — фактический класс; столбцы — предсказанный класс.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_business_metrics(
    model_a: dict[str, Any], model_b: dict[str, Any], output_path: Path
) -> None:
    business_a = model_a.get("business_metrics")
    business_b = model_b.get("business_metrics")
    if not isinstance(business_a, dict) or not isinstance(business_b, dict):
        raise ValueError("'business_metrics' missing for one or both models")

    metrics = [
        ("Одобрено заявок", "approved_applications", "{:.0f}"),
        ("Доля одобрения", "approval_rate", "{:.1%}"),
        ("Bad rate среди одобренных", "bad_rate_among_approved", "{:.1%}"),
        ("Расчётная стоимость ошибок", "estimated_cost_units", "{:,.0f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (title, key, value_format) in zip(axes.flat, metrics):
        values = [
            require_number(business_a, key, "Model A business_metrics"),
            require_number(business_b, key, "Model B business_metrics"),
        ]
        bars = ax.bar(["Model A\nCatBoost", "Model B\nLightGBM"], values)
        ax.set_ylim(0, max(values) * 1.22 if max(values) else 1)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.bar_label(
            bars,
            labels=[value_format.format(value) for value in values],
            padding=3,
            fontsize=9,
        )
        if key in ("approval_rate", "bad_rate_among_approved"):
            ax.set_ylim(0, max(values) * 1.25 if max(values) else 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    fig.suptitle("Бизнес-метрики моделей A и B", fontsize=14)
    fig.text(
        0.5,
        0.01,
        "Стоимость ошибок указана в условных единицах; это учебное допущение, не реальные финансовые потери.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    drift = load_json(DRIFT_REPORT)
    ab = load_json(AB_REPORT)
    model_a, model_b = get_model_reports(ab)

    outputs = [
        REPORTS_DIR / "01_data_drift_psi.png",
        REPORTS_DIR / "02_model_metrics_comparison.png",
        REPORTS_DIR / "03_confusion_matrices.png",
        REPORTS_DIR / "04_business_metrics.png",
    ]

    save_psi_chart(drift, outputs[0])
    save_metric_comparison(model_a, model_b, outputs[1])
    save_confusion_matrices(model_a, model_b, outputs[2])
    save_business_metrics(model_a, model_b, outputs[3])

    print("Charts generated successfully:")
    for path in outputs:
        print(f"  {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Chart generation failed: {exc}") from exc
