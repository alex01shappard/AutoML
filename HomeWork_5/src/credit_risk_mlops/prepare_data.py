
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
DESIRED_BAD_RATE = 0.40

# Корневая папка HomeWork_5
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_credit_data():
    """Загружает и подготавливает German Credit."""

    print("Загружаем German Credit из OpenML...")

    credit = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True
    )

    X = credit.data.copy()

    y = (
        credit.target
        .astype(str)
        .str.lower()
        .map({"good": 0, "bad": 1})
    )

    if y.isna().any():
        raise ValueError("Не удалось преобразовать target.")

    df = X.copy()
    df["target"] = y.astype(int)

    print("Размер датасета:", df.shape)
    print("Распределение классов:")
    print(df["target"].value_counts(normalize=True))

    return df


def create_current_dataset(reference):
    """Создаёт искусственный drift в данных."""

    good_rows = reference[reference["target"] == 0]
    bad_rows = reference[reference["target"] == 1]

    n_current = len(reference)

    n_bad = int(round(n_current * DESIRED_BAD_RATE))
    n_good = n_current - n_bad

    current_good = good_rows.sample(
        n=n_good,
        replace=n_good > len(good_rows),
        random_state=RANDOM_STATE
    )

    current_bad = bad_rows.sample(
        n=n_bad,
        replace=n_bad > len(bad_rows),
        random_state=RANDOM_STATE + 1
    )

    current = pd.concat(
        [current_good, current_bad]
    )

    current = current.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Искусственный сдвиг возраста
    current["age"] = (
        pd.to_numeric(current["age"]) + 5
    )

    return current


def prepare_datasets():
    """Создаёт Train, Reference, Current и Test."""

    df = load_credit_data()

    # Сначала отделяем независимый Test
    train_val, test = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["target"]
    )

    # Остальные данные делим на Train и Reference
    train, reference = train_test_split(
        train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=train_val["target"]
    )

    train = train.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Создаём искусственный drift из Reference
    current = create_current_dataset(reference)

    # Сохраняем выборки
    datasets = {
        "train.csv": train,
        "reference.csv": reference,
        "current.csv": current,
        "test.csv": test
    }

    for filename, dataset in datasets.items():
        path = DATA_DIR / filename
        dataset.to_csv(path, index=False)
        print(f"Сохранён файл: {path}")

    print("\n========== DATASET SUMMARY ==========")

    for name, dataset in datasets.items():
        print(
            f"{name}: {dataset.shape}, "
            f"bad rate = {dataset['target'].mean():.3f}, "
            f"mean age = {dataset['age'].mean():.2f}"
        )

    print("\nПодготовка данных завершена!")


if __name__ == "__main__":
    prepare_datasets()
