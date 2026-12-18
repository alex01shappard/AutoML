
from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target"
PSI_THRESHOLD = 0.20
EPSILON = 1e-6


def calculate_psi(reference, current, epsilon=EPSILON):
    """
    Рассчитывает PSI между двумя распределениями.
    """

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = np.nan_to_num(reference, nan=0.0)
    current = np.nan_to_num(current, nan=0.0)

    reference = np.clip(reference, epsilon, None)
    current = np.clip(current, epsilon, None)

    return float(
        np.sum(
            (current - reference)
            * np.log(current / reference)
        )
    )


def numeric_psi(reference, current):
    """
    PSI для числового признака.
    Границы интервалов определяются по Reference.
    """

    reference = pd.to_numeric(
        reference, errors="coerce"
    )

    current = pd.to_numeric(
        current, errors="coerce"
    )

    # Квантили Reference
    quantiles = np.linspace(0, 1, 11)

    edges = np.unique(
        reference.dropna().quantile(quantiles).values
    )

    # Обрабатываем константные признаки
    if len(edges) < 2:
        edges = np.array([
            reference.min() - 1,
            reference.max() + 1
        ])

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    cur_bins = pd.cut(
        current,
        bins=edges,
        include_lowest=True
    )

    categories = ref_bins.cat.categories

    ref_dist = (
        ref_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    cur_dist = (
        cur_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    # Отдельно учитываем пропуски
    ref_missing = reference.isna().mean()
    cur_missing = current.isna().mean()

    ref_values = np.append(
        ref_dist.values,
        ref_missing
    )

    cur_values = np.append(
        cur_dist.values,
        cur_missing
    )

    return calculate_psi(ref_values, cur_values)


def categorical_psi(reference, current):
    """
    PSI для категориального признака.
    """

    reference = reference.astype("string").fillna("MISSING")
    current = current.astype("string").fillna("MISSING")

    categories = sorted(
        set(reference.unique()) | set(current.unique())
    )

    ref_dist = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    cur_dist = (
        current.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    return calculate_psi(
        ref_dist.values,
        cur_dist.values
    )


def detect_drift():
    """
    Сравнивает Reference и Current.
    Возвращает PSI для каждого признака и общий статус.
    """

    reference_path = DATA_DIR / "reference.csv"
    current_path = DATA_DIR / "current.csv"

    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    if not current_path.exists():
        raise FileNotFoundError(current_path)

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    # Target исключаем из мониторинга признаков
    feature_columns = [
        col for col in reference.columns
        if col != TARGET
    ]

    if set(feature_columns) != {
        col for col in current.columns
        if col != TARGET
    }:
        raise ValueError(
            "Колонки Reference и Current не совпадают."
        )

    results = {}

    for column in feature_columns:

        if (
            pd.api.types.is_numeric_dtype(reference[column])
            and pd.api.types.is_numeric_dtype(current[column])
        ):
            psi = numeric_psi(
                reference[column],
                current[column]
            )

            feature_type = "numeric"

        else:
            psi = categorical_psi(
                reference[column],
                current[column]
            )

            feature_type = "categorical"

        results[column] = {
            "type": feature_type,
            "psi": round(psi, 6),
            "drift_detected": psi > PSI_THRESHOLD
        }

    max_psi = max(
        item["psi"] for item in results.values()
    )

    drifted_features = [
        name
        for name, item in results.items()
        if item["drift_detected"]
    ]

    # Диагностическая информация по target
    target_info = {
        "reference_bad_rate": float(
            reference[TARGET].mean()
        ),
        "current_bad_rate": float(
            current[TARGET].mean()
        )
    }

    report = {
        "threshold": PSI_THRESHOLD,
        "max_psi": max_psi,
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "features": results,
        "target_diagnostic": target_info
    }

    # Сохраняем отчёт
    report_path = REPORTS_DIR / "drift_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4
        )

    return report


def main():

    print("=" * 55)
    print("DATA DRIFT MONITORING")
    print("=" * 55)

    report = detect_drift()

    print("\nPSI по признакам:")

    for name, result in report["features"].items():

        status = (
            "DRIFT"
            if result["drift_detected"]
            else "OK"
        )

        print(
            f"{name:25} "
            f"PSI = {result['psi']:.4f} "
            f"[{status}]"
        )

    print("\nМаксимальный PSI:", report["max_psi"])

    print(
        "Reference bad rate:",
        report["target_diagnostic"]["reference_bad_rate"]
    )

    print(
        "Current bad rate:",
        report["target_diagnostic"]["current_bad_rate"]
    )

    if report["drift_detected"]:
        print("\nDRIFT DETECTED!")
        print("Признаки:", report["drifted_features"])
        print("Необходимо переобучение модели.")
    else:
        print("\nDRIFT NOT DETECTED.")
        print("Переобучение не требуется.")

    print("\nОтчёт сохранён:")
    print(REPORTS_DIR / "drift_report.json")


if __name__ == "__main__":
    main()
