# HomeWork 5 — ML-процесс от мониторинга до A/B-теста

## 1. Описание проекта

Проект реализует учебный MLOps-конвейер для задачи оценки кредитного риска на наборе данных German Credit.

Цель — продемонстрировать полный жизненный цикл моделей машинного обучения:

1. Подготовка данных и обучение базовой модели.
2. Мониторинг дрейфа данных (Data Drift) с помощью PSI.
3. Автоматическое переобучение при превышении порога drift.
4. Выбор модели с помощью PyCaret AutoML.
5. Регистрация моделей и управление версиями через MLflow Model Registry.
6. Маршрутизация запросов между моделями через Flask A/B Router.
7. Сравнение моделей по ML-, бизнес- и статистическим метрикам.
8. Принятие решения о переводе модели в Production.
9. Автоматические тесты ключевых компонентов.

Это учебная реализация. A/B-сравнение моделей проводится офлайн на общей независимой тестовой выборке; оно не является полноценным рандомизированным онлайн-экспериментом.

## 2. Используемые технологии

- Python 3.11
- Apache Airflow 2.10.4
- PyCaret 3.3.2
- MLflow 2.16.0
- CatBoost 1.2.10
- LightGBM через PyCaret
- Flask 2.2.5
- pandas 2.1.4
- NumPy 1.26.4
- scikit-learn 1.4.2
- SciPy
- SQLite
- unittest

Для установки и управления пакетами в используемом окружении применяется `uv`.

## 3. Структура проекта

```text
HomeWork_5/
├── README.md
├── app.py
├── dags/
│   └── credit_drift_retraining.py
├── data/
│   ├── train.csv
│   ├── reference.csv
│   ├── current.csv
│   └── test.csv
├── logs/
│   └── ab_predictions.csv
├── models/
│   ├── catboost_baseline.cbm
│   ├── catboost_retrained.cbm
│   ├── pycaret_candidate.pkl
│   └── model_metadata.json
├── reports/
│   ├── drift_report.json
│   ├── baseline_metrics.json
│   ├── retrained_metrics.json
│   ├── automl_leaderboard.csv
│   ├── pycaret_candidate_metrics.json
│   ├── mlflow_registry_report.json
│   ├── ab_test_report.json
│   ├── ab_test_comparison.csv
│   ├── ab_test_predictions.csv
│   └── mlflow_promotion_report.json
├── src/
│   └── credit_risk_mlops/
│       ├── __init__.py
│       ├── prepare_data.py
│       ├── train_baseline.py
│       ├── drift_monitor.py
│       ├── automl.py
│       ├── mlflow_registry.py
│       ├── evaluation.py
│       └── apply_ab_decision.py
└── tests/
    └── test_project.py
```

Дополнительные служебные файлы, базы SQLite и журналы Airflow/MLflow создаются во время работы.

## 4. Данные

Используется German Credit из OpenML.

Целевая переменная:
- `0` — Good credit;
- `1` — Bad credit.

Подготовленные файлы:
- `train.csv` — 600 строк, обучающая выборка;
- `reference.csv` — 200 строк, эталонный профиль для мониторинга;
- `current.csv` — синтетически изменённая версия reference для имитации дрейфа;
- `test.csv` — 200 строк, независимая тестовая выборка.

В `current.csv` искусственно изменены характеристики данных: в частности, возраст увеличен на 5 лет, доля класса Bad credit повышена до 40%.

Важно: `current.csv` создан на основе `reference.csv` для учебной симуляции. В реальном мониторинге целевая переменная обычно недоступна в момент получения новых объектов, поэтому PSI рассчитывается по признакам без использования `target`.

## 5. Мониторинг дрейфа и переобучение

Модуль `drift_monitor.py` рассчитывает Population Stability Index (PSI) для признаков.

Используемый порог:

```text
PSI threshold = 0.20
```

Результат мониторинга:

```text
Maximum PSI: 1.706509
Drift detected: True
Drifted feature: age
```

Так как PSI для `age` превышает заданный порог, мониторинг обнаруживает дрейф.

Airflow DAG `credit_drift_retraining` выполняет:
1. Проверку дрейфа.
2. Выбор следующей задачи по результату PSI.
3. Переобучение CatBoost при обнаружении дрейфа.
4. Завершение процесса без переобучения, если дрейф не обнаружен.

Расписание DAG — ежедневно (`@daily`). DAG также можно запустить вручную.

Переобученная модель сохраняется отдельно от исходной базовой модели.

Метрики переобученной CatBoost-модели на тестовой выборке:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7750 |
| Precision | 0.6596 |
| Recall | 0.5167 |
| F1 | 0.5794 |
| ROC-AUC | 0.7977 |

## 6. PyCaret AutoML — Model B

Модуль `automl.py` выполняет автоматический подбор классификатора.

Основные настройки:
- `setup(log_experiment=True)`;
- стратифицированное разбиение;
- 5-fold cross-validation;
- `compare_models(sort="F1")`;
- выбор лучшей модели по F1;
- финализация и сохранение модели;
- регистрация экспериментов в MLflow Tracking.

По результатам cross-validation лучшей моделью стал LightGBM.

Результат CV для выбранной модели:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7542 |
| Precision | 0.6231 |
| Recall | 0.4862 |
| F1 | 0.5429 |
| AUC | 0.7577 |

Выбранная модель сохранена как `models/pycaret_candidate.pkl`.

Тестовая выборка не используется для выбора модели и применяется отдельно для итоговой оценки.

## 7. MLflow Model Registry

Модуль `mlflow_registry.py` регистрирует две модели в локальном SQLite Model Registry:

| Модель | Роль | Версия | Stage |
|---|---|---:|---|
| CreditRiskCatBoost | Model A — baseline | 1 | Production |
| CreditRiskPyCaret | Model B — AutoML candidate | 1 | Staging |

Используется отдельная база:

```text
mlflow_registry.db
```

MLflow 2.16.0 выбран для совместимости с PyCaret 3.3.2 и stage-based API, требуемым в учебной работе. В более новых версиях MLflow классические Registry Stages помечены как устаревающий механизм.

## 8. Flask A/B Router

Файл `app.py` реализует HTTP API для направления запросов к зарегистрированным моделям.

При запуске приложения:
- Model A загружается из MLflow Stage `Production`;
- Model B загружается из MLflow Stage `Staging`.

Распределение трафика выполняется детерминированно по хешу `user_id`. Один и тот же пользователь получает одну и ту же группу при неизменной конфигурации трафика.

Поддерживаемые режимы:
- 70% Model A / 30% Model B;
- 50% Model A / 50% Model B.

### API endpoints

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/` | Информация о сервисе |
| GET | `/health` | Проверка состояния и загруженных моделей |
| GET | `/config/traffic` | Текущие доли трафика |
| POST | `/config/traffic` | Изменение доли Model A |
| POST | `/predict` | Получение предсказания |

Пример переключения на 50/50:

```bash
curl -X POST http://127.0.0.1:5000/config/traffic \
  -H "Content-Type: application/json" \
  -d '{"model_a_percent": 50}'
```

Для отправки предсказания в `/predict` передаются:
- `user_id` — идентификатор пользователя;
- `features` — объект со всеми 20 признаками модели.

Сервис проверяет наличие обязательных признаков и отсутствие неизвестных признаков.

Каждый запрос записывается в:

```text
logs/ab_predictions.csv
```

Журнал содержит дату и время, request ID, user ID, назначенную модель, версию, стадию Registry, входные признаки и предсказание.

Доли 70/30 и 50/50 задают пропорции хеш-бакетов. На небольшом количестве запросов фактическое число обращений к моделям не обязано совпадать с этими процентами.

Конфигурация трафика хранится в памяти процесса и возвращается к 70/30 после перезапуска приложения.

## 9. Офлайн A/B-сравнение

Модуль `evaluation.py` загружает Model A и Model B и оценивает их на одной и той же независимой тестовой выборке из 200 наблюдений.

### ML-метрики

| Метрика | Model A: CatBoost | Model B: LightGBM |
|---|---:|---:|
| Accuracy | 0.7400 | 0.7600 |
| Precision | 0.5588 | 0.6154 |
| Recall | 0.6333 | 0.5333 |
| F1 | 0.5938 | 0.5714 |
| ROC-AUC | 0.7626 | 0.7745 |

### Confusion matrix

Model A:

```text
                 Predicted
                 0    1
Actual 0       110   30
Actual 1        22   38
```

Model B:

```text
                 Predicted
                 0    1
Actual 0       120   20
Actual 1        28   32
```

### Бизнес-метрики

Для учебной оценки используются условные стоимости ошибок:
- False Negative — 500 единиц;
- False Positive — 50 единиц.

False Negative означает, что рискованный заёмщик ошибочно классифицирован как надёжный. False Positive означает, что надёжный заёмщик ошибочно классифицирован как рискованный.

| Показатель | Model A | Model B |
|---|---:|---:|
| Одобрено заявок | 132 | 148 |
| Доля одобрения | 66% | 74% |
| Bad rate среди одобренных | 16.67% | 18.92% |
| Расчётная стоимость ошибок | 12 500 | 15 000 |

Стоимость ошибок — учебная модель с условными коэффициентами, а не фактические финансовые потери банка.

### Статистические тесты

Для парных предсказаний на одних и тех же объектах использован точный тест Мак-Немара.

```text
A wrong / B correct: 23
A correct / B wrong: 19
McNemar p-value: 0.64397
```

Для сравнения потерь на отдельных объектах использован парный t-test для log loss:

```text
Mean log loss A: 0.67442
Mean log loss B: 0.60538
Paired t-test p-value: 0.33724
```

Оба p-value больше 0.05. Статистически значимого различия по выбранным проверкам не обнаружено.

### Итоговое решение

```text
KEEP_MODEL_A_IN_PRODUCTION
```

Model A остаётся в Production, Model B остаётся в Staging.

Причины:
1. У Model A выше Recall и F1.
2. Расчётная стоимость ошибок Model A ниже.
3. Статистически значимое преимущество Model B не установлено.

Решение сохраняется в `reports/ab_test_report.json` и применяется к MLflow Registry скриптом `apply_ab_decision.py`.

## 10. Запуск проекта

Команды выполняются из корневой папки `HomeWork_5` в активированном виртуальном окружении.

### Подготовка данных и моделей

```bash
PYTHONPATH=src python -m credit_risk_mlops.prepare_data
```

```bash
PYTHONPATH=src python -m credit_risk_mlops.train_baseline
```

### PyCaret AutoML

```bash
PYTHONPATH=src python -m credit_risk_mlops.automl
```

### Регистрация моделей

```bash
PYTHONPATH=src python -m credit_risk_mlops.mlflow_registry
```

### Airflow

Настройка переменных окружения:

```bash
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PYTHONPATH="$PWD/src:$PWD"
```

Проверка DAG:

```bash
airflow dags list
airflow tasks list credit_drift_retraining
```

Ручной запуск DAG:

```bash
airflow dags trigger credit_drift_retraining
```

Для локального интерфейса Airflow можно запустить scheduler и webserver в отдельных терминалах:

```bash
airflow scheduler
```

```bash
airflow webserver
```

### Flask A/B Router

В отдельном терминале:

```bash
PYTHONPATH=src python app.py
```

Сервис доступен по адресу:

```text
http://127.0.0.1:5000
```

### Офлайн A/B-оценка

```bash
PYTHONPATH=src python -m credit_risk_mlops.evaluation
```

### Применение решения к Registry

```bash
PYTHONPATH=src python -m credit_risk_mlops.apply_ab_decision
```

### Автоматические тесты

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## 11. Результаты и артефакты

Основные результаты находятся в папке `reports/`:

| Файл | Назначение |
|---|---|
| `drift_report.json` | Результат PSI-мониторинга |
| `baseline_metrics.json` | Метрики исходного CatBoost |
| `retrained_metrics.json` | Метрики переобученного CatBoost |
| `automl_leaderboard.csv` | Таблица сравнения моделей PyCaret |
| `pycaret_candidate_metrics.json` | Тестовые метрики Model B |
| `mlflow_registry_report.json` | Результат регистрации моделей |
| `ab_test_report.json` | Итог A/B-сравнения и статистика |
| `ab_test_comparison.csv` | Сравнение основных метрик |
| `ab_test_predictions.csv` | Предсказания двух моделей на тестовой выборке |
| `mlflow_promotion_report.json` | Итоговые стадии моделей в Registry |

## 12. Ограничения учебной реализации

- Drift создаётся искусственно для демонстрации мониторинга и переобучения.
- Целевая переменная `current.csv` доступна для анализа в симуляции, но не используется при PSI-мониторинге.
- A/B-сравнение выполняется офлайн на общей тестовой выборке, а не на реальном потоке случайно распределённых пользователей.
- Бизнес-стоимости ошибок заданы как иллюстративные допущения.
- Flask запускается на встроенном development server; для промышленной эксплуатации нужен production WSGI server, контроль доступа, мониторинг и безопасное хранение конфигурации.
- Трафик распределяется детерминированно по `user_id`; доли хеш-бакетов не гарантируют точное соотношение запросов на малой выборке.

## 13. Автоматические тесты

В проекте используется `unittest`.

Тесты проверяют:
- наличие файлов моделей и подготовленных наборов данных;
- размеры и структуру train/test;
- согласованность отчётов A/B и MLflow Registry;
- наличие предсказаний для 200 тестовых объектов;
- преобразование входных признаков;
- обработку отсутствующих и лишних признаков;
- распределение пользователей по группам 70/30 и 50/50;
- стабильность назначения одного пользователя.

Последний проверенный результат:

```text
Ran 13 tests
OK
```

## 14. Итог

Реализован учебный MLOps-процесс от обнаружения дрейфа данных до регистрации, маршрутизации, оценки и принятия решения по моделям.

По результатам проведённого офлайн A/B-сравнения CatBoost baseline оставлен в Production, а PyCaret/LightGBM candidate — в Staging.
