# HomeWork 5 — MLOps-процесс: от мониторинга Data Drift до A/B-сравнения моделей

> Учебный проект по MLOps на задаче оценки кредитного риска German Credit. README описывает не только назначение модулей, но и то, как проект был подготовлен и запущен в WSL Ubuntu, где находится Python-окружение, как открыть веб-интерфейсы и где искать результаты.

---

## 1. Среда разработки и расположение проекта

### 1.1. Где и как запускался проект

Проект запускался из **WSL 2 с Ubuntu**. Команды Python, Airflow, MLflow и Flask выполняются в терминале Ubuntu (WSL), а веб-интерфейсы открываются в браузере Windows через `localhost`.

Это важно: путь `/mnt/c/...` — это Windows-диск `C:`, подключённый внутри WSL. Путь `/home/...` — файловая система Linux внутри WSL.

**Рабочая папка проекта:**

```text
/mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
```

В Windows эта же папка находится здесь:

```text
C:\Users\wilfr\OneDrive\Desktop\Projects\AutoML\HomeWork_5
```

**Существующее виртуальное окружение Python:**

```text
/home/wilfred/projects/mlops_hw5/.venv
```

Python в ходе работы запускался именно из этого окружения:

```text
/home/wilfred/projects/mlops_hw5/.venv/bin/python
```

То есть исходный код и файлы проекта находятся в `HomeWork_5` на диске `C:`, а виртуальное окружение расположено отдельно — в `/home/wilfred/projects/mlops_hw5/.venv`. Это не локальная папка `.venv` внутри `HomeWork_5`. При открытии нового терминала нужно активировать именно уже существующее окружение, а не создавать другое.

### 1.2. Активация окружения

Все команды ниже выполняются в **терминале WSL Ubuntu**.

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate
```

После активации в начале приглашения терминала должно отображаться `(.venv)`.

Проверить, какой Python используется:

```bash
which python
python --version
```

Ожидаемый путь к интерпретатору:

```text
/home/wilfred/projects/mlops_hw5/.venv/bin/python
```

Проверить наличие основных библиотек:

```bash
python -m pip show apache-airflow mlflow pycaret catboost flask matplotlib
```

Если нужно установить отдельную отсутствующую библиотеку, сначала убедиться, что активировано нужное окружение, а затем установить пакет в него. Например:

```bash
python -m pip install matplotlib
```

В ходе подготовки графиков `matplotlib` уже был найден в этом окружении (версия `3.7.5`).

### 1.3. Почему не запускался `uv sync`

`uv` — инструмент управления Python-проектами и зависимостями. Команда `uv sync` синхронизирует окружение с зависимостями, записанными в конфигурации проекта и lock-файле. Она может добавить, обновить или удалить пакеты.

В этой работе уже существовало окружение `/home/wilfred/projects/mlops_hw5/.venv`, поэтому я не стал выполнять `uv sync`, чтобы случайно не изменить его состав. Для запуска проекта использовалась активация существующего окружения через `source .../bin/activate`.

Команда `uv sync` для текущего сценария не требуется.

### 1.4. Проверка, что терминал находится в корне проекта

```bash
pwd
ls -l README.md app.py dags/credit_drift_retraining.py
ls src/credit_risk_mlops
```

Первая команда должна показать папку `.../HomeWork_5`. Если `README.md`, `app.py` и DAG не находятся, сначала нужно перейти в правильную папку проекта.

---

## 2. Назначение проекта

Проект реализует учебный MLOps-конвейер для задачи классификации кредитных заявок на наборе данных **German Credit**.

Цель — показать основные этапы жизненного цикла ML-модели:

1. Подготовить данные и обучить базовую модель.
2. Сравнить текущие данные с эталонными и обнаружить Data Drift.
3. Запустить переобучение при превышении порога дрейфа.
4. Подобрать модель с помощью PyCaret AutoML.
5. Сохранить модели и зарегистрировать их версии в MLflow Model Registry.
6. Направлять запросы в разные модели через Flask A/B Router.
7. Сравнить модели по ML-метрикам, бизнес-показателям и статистическим тестам.
8. Принять решение: оставить текущую модель в Production или продвинуть кандидата.
9. Проверить основные компоненты автоматическими тестами.

**Важное уточнение:** A/B-сравнение в этом проекте — offline paired comparison на общей тестовой выборке. Это не полноценный онлайн A/B-эксперимент с реальным случайным распределением пользователей и сбором бизнес-результатов в течение эксперимента. Flask-приложение отдельно демонстрирует механизм маршрутизации трафика.

---

## 3. Используемые технологии

Основной стек проекта:

| Компонент | Технология / версия | Для чего используется |
|---|---|---|
| Операционная среда | WSL 2 + Ubuntu | Выполнение команд и запуск сервисов Linux |
| Python | 3.11 | Основной язык проекта |
| Оркестрация | Apache Airflow 2.10.4 | DAG мониторинга drift и ветвления на retraining |
| AutoML | PyCaret 3.3.2 | Сравнение классификаторов и выбор кандидата |
| Tracking / Registry | MLflow 2.16.0 | Эксперименты, метрики, версии и стадии моделей |
| Базовая модель | CatBoost 1.2.10 | Baseline и повторное обучение |
| Модель-кандидат | LightGBM через PyCaret | Кандидат, выбранный AutoML |
| API | Flask 2.2.5 | HTTP API и A/B-маршрутизация |
| Работа с данными | pandas 2.1.4, NumPy 1.26.4 | Табличные данные и вычисления |
| ML-библиотеки | scikit-learn 1.4.2, SciPy | Метрики, CV и статистические тесты |
| Хранилище Registry | SQLite | Локальная база MLflow |
| Тестирование | unittest | Автоматические проверки |
| Графики | matplotlib 3.7.5 | Построение графиков для отчёта (если используется скрипт генерации графиков) |

Версии приведены по конфигурации и проверкам проекта на момент выполнения работы. При переносе проекта на другую машину фактические версии нужно проверить в окружении.

---

## 4. Структура проекта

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

Во время запуска также могут появляться служебные файлы и папки: `.airflow/` (локальные данные Airflow), `mlflow_registry.db` (SQLite-база MLflow), журналы, кэш и временные файлы. Их наличие зависит от того, какие этапы запускались.

### Назначение основных папок

- `data/` — подготовленные обучающие, эталонные, текущие и тестовые данные.
- `models/` — сохранённые модели и метаданные.
- `reports/` — итоговые метрики, таблицы, отчёты drift, A/B и Registry.
- `dags/` — DAG-файлы Airflow.
- `src/credit_risk_mlops/` — Python-модули с ML-логикой.
- `logs/` — журнал запросов Flask A/B Router.
- `tests/` — автоматические тесты.

---

## 5. Данные и постановка задачи

Используется German Credit. Целевая переменная интерпретируется следующим образом:

- `0` — Good credit (кредитоспособный клиент);
- `1` — Bad credit (клиент с повышенным кредитным риском).

Подготовленные наборы данных:

| Файл | Размер | Назначение |
|---|---:|---|
| `data/train.csv` | 600 строк | Обучение базовой модели |
| `data/reference.csv` | 200 строк | Эталонное распределение признаков для drift monitoring |
| `data/current.csv` | 200 строк | Текущая выборка для имитации дрейфа |
| `data/test.csv` | 200 строк | Независимая выборка для итоговой оценки моделей |

Для учебной симуляции `current.csv` изменён относительно `reference.csv`: в частности, возраст (`age`) искусственно увеличен на 5 лет. Также в диагностике указана доля `Bad credit`: 30% в reference и 40% в current.

`current.csv` — синтетическая имитация изменения входящего потока, а не реальные новые клиентские данные. При обычном мониторинге PSI рассчитывается по признакам. Истинная целевая переменная для новых объектов часто становится известна только позднее, поэтому `target` не следует считать обязательным входом PSI-мониторинга.

---

## 6. Data Drift: расчёт PSI

Модуль:

```text
src/credit_risk_mlops/drift_monitor.py
```

Для контроля изменения распределений признаков используется **PSI (Population Stability Index)**. Значение PSI рассчитывается отдельно для признаков reference- и current-выборок.

Используемый порог:

```text
PSI threshold = 0.20
```

Результат из `reports/drift_report.json`:

```text
Maximum PSI: 1.706509
Drift detected: True
Drifted feature: age
```

PSI для `age` равен `1.706509`, что существенно выше порога `0.20`. Остальные признаки в сохранённом отчёте порог не превысили.

Важные поля `drift_report.json`:

- `threshold` — установленный порог PSI;
- `max_psi` — максимальный PSI среди признаков;
- `drift_detected` — обнаружен ли дрейф;
- `drifted_features` — список признаков с превышением порога;
- `features` — PSI и статус каждого признака;
- `target_diagnostic` — дополнительное сравнение долей целевого класса в учебной симуляции.

---

## 7. Airflow: мониторинг и retraining DAG

DAG находится в файле:

```text
dags/credit_drift_retraining.py
```

Имя DAG:

```text
credit_drift_retraining
```

Расписание:

```text
@daily
```

DAG содержит следующие основные задачи:

1. `check_drift` — запускает проверку дрейфа и получает результат.
2. `choose_next_task` — выбирает следующую ветку на основе результата drift monitoring.
3. `retrain_model` — запускает переобучение CatBoost, если drift обнаружен.
4. `skip_retraining` — ветка, которая пропускает переобучение, если drift не обнаружен.
5. `finish` — завершающая задача DAG.

### Что важно понимать про фактическую реализацию

Текущий DAG автоматизирует **проверку drift и ветвление на повторное обучение CatBoost**. Он не запускает внутри себя полный конвейер `PyCaret AutoML → регистрация в MLflow → Flask A/B → статистическое решение`. Эти части проекта выполняются отдельными модулями/командами и связаны результатами через сохранённые файлы и MLflow Registry.

Это существенное ограничение текущей оркестрации и его нужно честно учитывать при демонстрации проекта.

### Запуск Airflow в WSL

Открыть первый терминал Ubuntu:

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate

export PROJECT_DIR="$PWD"
export AIRFLOW_HOME="$PROJECT_DIR/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PROJECT_DIR/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"

airflow standalone
```

`airflow standalone` поднимает локальную конфигурацию Airflow, базу метаданных, scheduler и webserver для локальной работы. При первом запуске в выводе терминала отображаются данные для входа в UI. Сохраните сгенерированный пароль.

Не закрывайте этот терминал, пока пользуетесь Airflow.

Откройте в браузере Windows:

```text
http://localhost:8080
```

В Airflow UI:

1. Найдите DAG `credit_drift_retraining`.
2. Убедитесь, что DAG включён.
3. Откройте DAG и вкладку `Grid`.
4. Для ручного запуска нажмите `Trigger DAG`.
5. Откройте задачу и вкладку `Logs`, если нужно изучить вывод выполнения.

CLI-проверки (в другом терминале WSL с теми же переменными окружения):

```bash
airflow dags list
airflow tasks list credit_drift_retraining
```

Для ручного запуска из CLI:

```bash
airflow dags trigger credit_drift_retraining
```

### Что было проверено

В Airflow UI были видны два успешных запуска DAG. В последнем проверенном запуске задачи `check_drift`, `choose_next_task`, `retrain_model` и `finish` завершились успешно. `skip_retraining` имела статус `skipped`, потому что BranchPythonOperator выбирает одну ветку; пропуск альтернативной ветки является ожидаемым поведением, а не ошибкой.

---

## 8. CatBoost: baseline и retraining

Модуль обучения базовой модели:

```text
src/credit_risk_mlops/train_baseline.py
```

Исходная модель сохраняется в:

```text
models/catboost_baseline.cbm
```

Переобученная модель сохраняется отдельно:

```text
models/catboost_retrained.cbm
```

Отдельные файлы позволяют сравнить baseline и retrained модель, не перезаписывая исходную модель.

Метрики baseline из `reports/baseline_metrics.json`:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7400 |
| Precision | 0.5588 |
| Recall | 0.6333 |
| F1-score | 0.5938 |
| ROC-AUC | 0.7626 |

Метрики retrained CatBoost из `reports/retrained_metrics.json`:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7750 |
| Precision | 0.6596 |
| Recall | 0.5167 |
| F1-score | 0.5794 |
| ROC-AUC | 0.7977 |

Метрики retrained-модели — отдельная оценка переобученного CatBoost. Не следует путать их с A/B-сравнением baseline CatBoost против PyCaret-кандидата: в A/B-отчёте у Model A другие сохранённые результаты (Accuracy 0.74 и F1 0.59375).

---

## 9. PyCaret AutoML: Model B

Модуль:

```text
src/credit_risk_mlops/automl.py
```

PyCaret используется для автоматического сравнения классификаторов и выбора кандидата.

Ключевые настройки проекта:

- `setup(log_experiment=True)` — настройка AutoML и логирование экспериментов;
- стратифицированное разбиение данных;
- 5-fold cross-validation;
- `compare_models(sort="F1")` — сравнение моделей по F1;
- сохранение выбранной модели.

Лидер по F1 в сохранённом CV leaderboard — **Light Gradient Boosting Machine (LightGBM)**.

Сохранённая модель:

```text
models/pycaret_candidate.pkl
```

Таблица сравнения моделей:

```text
reports/automl_leaderboard.csv
```

CV-метрики выбранной модели из leaderboard:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7542 |
| Precision | 0.6231 |
| Recall | 0.4862 |
| F1 | 0.5429 |
| AUC | 0.7577 |

Тестовая выборка используется отдельно для итоговой оценки кандидата, а не для выбора модели по CV. Поэтому CV-метрики из `automl_leaderboard.csv` отличаются от тестовых метрик кандидата в `pycaret_candidate_metrics.json` и `ab_test_report.json`.

---

## 10. MLflow Tracking и Model Registry

Модуль:

```text
src/credit_risk_mlops/mlflow_registry.py
```

В проекте MLflow используется для хранения экспериментов/метрик и регистрации версий моделей.

### Где находится база MLflow

В коде задано:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MLFLOW_DB = PROJECT_ROOT / "mlflow_registry.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
```

При текущем расположении проекта база находится здесь:

```text
/mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5/mlflow_registry.db
```

Тот же путь указан в `reports/ab_test_report.json` и `reports/mlflow_registry_report.json`:

```text
sqlite:////mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5/mlflow_registry.db
```

`Tracking URI` и `Registry URI` устанавливаются на одну и ту же SQLite-базу.

### Зарегистрированные модели

По сохранённым Registry-отчётам:

| Registry name | Роль | Версия | Stage |
|---|---|---:|---|
| `CreditRiskCatBoost` | Model A — CatBoost baseline | 1 | Production |
| `CreditRiskPyCaret` | Model B — PyCaret/LightGBM candidate | 1 | Staging |

### Запуск MLflow UI

Откройте **второй терминал WSL**. Активируй то же окружение и перейди в корень проекта:

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate
```

Запустите UI, подключив именно существующую базу проекта:

```bash
mlflow ui \
  --backend-store-uri "sqlite:////mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5/mlflow_registry.db" \
  --host 0.0.0.0 \
  --port 5001
```

Не закрывайте этот терминал, пока нужен MLflow UI.

Откройте в браузере Windows:

```text
http://localhost:5001
```

В интерфейсе проверьте разделы `Experiments` и `Models` / `Model Registry` (названия пунктов зависят от версии UI). В Registry должны отображаться `CreditRiskCatBoost` и `CreditRiskPyCaret`, а версии — иметь стадии Production и Staging соответственно.

**Важно:** если запустить MLflow UI без правильного `--backend-store-uri`, UI может подключиться к другой или пустой базе, и старые запуски/модели не будут видны. Поэтому используйте путь из кода и отчётов выше.

В проекте используется MLflow 2.16.0. В более новых версиях MLflow stage-based workflow может отличаться; для воспроизведения текущего проекта придерживайтесь зафиксированной версии окружения.

---

## 11. Flask A/B Router

Файл API:

```text
app.py
```

Flask-приложение предоставляет HTTP API для маршрутизации запросов между двумя зарегистрированными моделями:

- Model A — CatBoost из Registry Stage `Production`;
- Model B — PyCaret-кандидат из Registry Stage `Staging`.

Распределение запросов выполняется детерминированно по хешу `user_id`. При неизменной конфигурации один и тот же пользователь направляется в одну и ту же группу. Это помогает сохранять стабильность назначенной группы.

Поддерживаются, например, такие пропорции:

- 70% Model A / 30% Model B;
- 50% Model A / 50% Model B.

Проценты задают границы хеш-бакетов. На небольшом количестве запросов фактическое число запросов к моделям может отличаться от целевого соотношения.

### API endpoints

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/` | Информация о сервисе |
| GET | `/health` | Проверка состояния сервиса и моделей |
| GET | `/config/traffic` | Просмотр текущего traffic split |
| POST | `/config/traffic` | Изменение доли Model A |
| POST | `/predict` | Получение предсказания |

### Запуск Flask

Откройте **третий терминал WSL**:

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate
PYTHONPATH=src python app.py
```

При стандартной конфигурации сервис доступен по адресу:

```text
http://localhost:5000
```

Проверка состояния:

```bash
curl http://127.0.0.1:5000/health
```

Просмотр долей трафика:

```bash
curl http://127.0.0.1:5000/config/traffic
```

Пример настройки 50/50:

```bash
curl -X POST http://127.0.0.1:5000/config/traffic \
  -H "Content-Type: application/json" \
  -d '{"model_a_percent": 50}'
```

Для `/predict` передаются `user_id` и объект `features` со всеми обязательными признаками модели. Сервис проверяет наличие обязательных полей и отклоняет неизвестные признаки.

Записи запросов сохраняются в:

```text
logs/ab_predictions.csv
```

Журнал включает временную отметку, request ID, user ID, назначенную модель, версию/стадию, признаки и предсказание.

Конфигурация traffic split хранится в памяти процесса и возвращается к значению по умолчанию 70/30 после перезапуска Flask.

---

## 12. Offline A/B comparison: ML-метрики, бизнес-метрики и статистика

Модуль оценки:

```text
src/credit_risk_mlops/evaluation.py
```

Он сравнивает две модели на **одной и той же тестовой выборке из 200 наблюдений**. Это парное сравнение: для каждого объекта есть истинная метка и предсказания обеих моделей.

### 12.1. ML-метрики

Источник: `reports/ab_test_report.json` и `reports/ab_test_comparison.csv`.

| Метрика | Model A — CatBoost | Model B — PyCaret candidate |
|---|---:|---:|
| Accuracy | 0.7400 | **0.7600** |
| Precision | 0.5588 | **0.6154** |
| Recall | **0.6333** | 0.5333 |
| F1-score | **0.5938** | 0.5714 |
| ROC-AUC | 0.7626 | **0.7745** |

Интерпретация:

- Model B имеет немного более высокие Accuracy, Precision и ROC-AUC.
- Model A имеет более высокие Recall и F1-score.
- Выбор модели нельзя делать по одной метрике: нужно также учитывать цену ошибок и статистическую неопределённость.

### 12.2. Confusion matrix

Для класса `1` (`Bad credit`) получены следующие значения.

Model A — CatBoost:

```text
                 Predicted
                 0    1
Actual 0       110   30
Actual 1        22   38
```

Model B — PyCaret candidate:

```text
                 Predicted
                 0    1
Actual 0       120   20
Actual 1        28   32
```

Обозначения:

- TN — Good credit правильно предсказан как Good credit;
- FP — Good credit ошибочно предсказан как Bad credit;
- FN — Bad credit ошибочно предсказан как Good credit;
- TP — Bad credit правильно предсказан как Bad credit.

Для кредитного риска особенно важен FN: рискованный заёмщик ошибочно признаётся надёжным.

### 12.3. Бизнес-метрики

В учебной модели стоимости ошибок заданы вручную:

- False Negative (рискованному заёмщику ошибочно одобрен кредит) — 500 условных единиц;
- False Positive (надёжному заёмщику ошибочно отказано) — 50 условных единиц.

Итоговая расчётная стоимость:

```text
Cost = FN * 500 + FP * 50
```

| Показатель | Model A | Model B |
|---|---:|---:|
| Одобрено заявок (predicted 0) | 132 | 148 |
| Отклонено заявок (predicted 1) | 68 | 52 |
| Approval rate | 66% | 74% |
| Bad rate среди одобренных | 16.67% | 18.92% |
| Расчётная стоимость ошибок | **12 500** | 15 000 |
| Стоимость на одну заявку | 62.5 | 75.0 |

Model B одобряет больше заявок, но среди одобренных выше доля Bad credit, а расчётная стоимость ошибок больше. Эти значения основаны на условных учебных коэффициентах и не являются реальными денежными потерями банка.

### 12.4. Статистические тесты

В отчёте используются два парных теста. Уровень значимости принят равным `alpha = 0.05`.

**1. Exact McNemar test** — сравнивает несовпадающие ошибки двух классификаторов на одних и тех же объектах.

```text
A wrong / B correct: 23
A correct / B wrong: 19
Discordant pairs: 42
p-value: 0.6439689564
```

Так как `p-value > 0.05`, статистически значимого различия в парных ошибках моделей не обнаружено.

**2. Paired t-test по Log Loss** — сравнивает попарные значения Log Loss для одних и тех же тестовых объектов.

```text
Mean Log Loss A: 0.6744195515
Mean Log Loss B: 0.6053774367
Mean difference (B - A): -0.0690421148
t-statistic: 0.9619507432
p-value: 0.3372417493
```

Средний Log Loss у B ниже, что численно лучше, но `p-value > 0.05`: статистически значимого различия по этому тесту не установлено.

**Как трактовать p-value:** оба значения выше 0.05. Мы не отвергаем нулевую гипотезу об отсутствии различий по соответствующему тесту. Это не означает, что модели доказанно одинаковы; для доказательства практической эквивалентности потребовался бы отдельный дизайн теста и заранее заданная граница эквивалентности.

### 12.5. Решение о модели в продакшен

В `reports/ab_test_report.json` сохранено:

```text
KEEP_MODEL_A_IN_PRODUCTION
```

Решение:

- `CreditRiskCatBoost`, версия 1 — `Production`;
- `CreditRiskPyCaret`, версия 1 — `Staging`.

Основания:

1. У Model A выше F1 и Recall.
2. Расчётная стоимость ошибок Model A ниже: 12 500 против 15 000.
3. Статистически значимое преимущество Model B не установлено.

Решение применяется модулем:

```text
src/credit_risk_mlops/apply_ab_decision.py
```

---

## 13. Где искать результаты и логи

Папка `reports/` — основное место для просмотра сохранённых результатов после выполнения модулей.

| Файл | Что в нём смотреть |
|---|---|
| `drift_report.json` | PSI, порог, признаки с drift |
| `baseline_metrics.json` | Метрики baseline CatBoost и confusion matrix |
| `retrained_metrics.json` | Метрики переобученного CatBoost |
| `automl_leaderboard.csv` | CV-сравнение моделей PyCaret |
| `pycaret_candidate_metrics.json` | Метрики PyCaret-кандидата на test |
| `ab_test_report.json` | Главный A/B-отчёт: метрики A/B, бизнес-показатели, McNemar, t-test, p-value и итоговое решение |
| `ab_test_comparison.csv` | Краткая таблица сравнения A/B |
| `ab_test_predictions.csv` | Попарные предсказания, вероятности, правильность и Log Loss для каждого тестового объекта |
| `mlflow_registry_report.json` | URI MLflow и зарегистрированные версии моделей |
| `mlflow_promotion_report.json` | Решение о стадиях Production/Staging |

Дополнительные файлы:

- `logs/ab_predictions.csv` — запросы, поступившие во Flask Router;
- `models/` — файлы сохранённых моделей;
- `.airflow/` — локальная служебная база и состояние Airflow (если `AIRFLOW_HOME` задан так, как в инструкции).

### Быстро посмотреть A/B-отчёт в терминале

```bash
python -m json.tool reports/ab_test_report.json
```

Посмотреть список отчётов:

```bash
ls -lh reports/
```

Найти в исходниках и отчётах упоминания статистических тестов:

```bash
grep -RniE "p.value|p_value|mcnemar|ttest|t_test|log_loss" reports/ src/
```

---

## 14. Полная последовательность запуска

Этот раздел описывает порядок выполнения этапов, если требуется повторно прогнать расчёты. **Не обязательно запускать все команды каждый раз**: если файлы в `data/`, `models/` и `reports/` уже существуют и нужно только открыть интерфейсы, используйте раздел 15.

Откройте WSL-терминал, перейдите в проект и активируйте окружение:

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
```

### Шаг 1. Подготовка данных

```bash
python -m credit_risk_mlops.prepare_data
```

Модуль подготавливает наборы данных в `data/`. Если требуется сохранить уже имеющиеся результаты без изменений, не запускайте этот шаг без необходимости: он может пересоздать подготовленные файлы.

### Шаг 2. Обучение baseline CatBoost

```bash
python -m credit_risk_mlops.train_baseline
```

Ожидаемые артефакты — `models/catboost_baseline.cbm` и baseline-отчёты в `reports/`.

### Шаг 3. Запуск мониторинга и переобучения

Основной управляемый способ — запустить Airflow и вручную выполнить DAG либо дождаться его расписания. Команда запуска Airflow приведена в разделе 7.

DAG вызывает drift-check и при обнаружении дрейфа запускает retraining CatBoost.

### Шаг 4. PyCaret AutoML

```bash
python -m credit_risk_mlops.automl
```

Ожидаемые артефакты — `models/pycaret_candidate.pkl`, `reports/automl_leaderboard.csv` и метрики кандидата.

### Шаг 5. Регистрация моделей в MLflow

```bash
python -m credit_risk_mlops.mlflow_registry
```

Модуль конфигурирует Tracking/Registry и регистрирует модели. Используется SQLite-база `mlflow_registry.db` в корне проекта.

### Шаг 6. Offline A/B evaluation

```bash
python -m credit_risk_mlops.evaluation
```

Ожидаемые результаты — `ab_test_report.json`, `ab_test_comparison.csv` и `ab_test_predictions.csv` в `reports/`.

### Шаг 7. Применение решения к Registry

```bash
python -m credit_risk_mlops.apply_ab_decision
```

Скрипт применяет решение по итогам offline A/B-сравнения и сохраняет отчёт о стадиях моделей.

### Шаг 8. Автоматические тесты

```bash
python -m unittest discover -s tests -v
```

Последний проверенный результат в рамках этой версии проекта:

```text
Ran 13 tests
OK
```

Если тесты запускаются после изменения кода или библиотек, результат нужно проверить заново.

---

## 15. Быстрый запуск трёх веб-сервисов для демонстрации

Для показа проекта удобнее открыть **три отдельных терминала WSL**. В каждом терминале перейти в папку проекта и активировать одно и то же виртуальное окружение.

Общая подготовка для каждого терминала:

```bash
cd /mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5
source /home/wilfred/projects/mlops_hw5/.venv/bin/activate
```

### Терминал 1 — Airflow

```bash
export PROJECT_DIR="$PWD"
export AIRFLOW_HOME="$PROJECT_DIR/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PROJECT_DIR/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
airflow standalone
```

Браузер:

```text
http://localhost:8080
```

### Терминал 2 — MLflow UI

```bash
mlflow ui \
  --backend-store-uri "sqlite:////mnt/c/Users/wilfr/OneDrive/Desktop/Projects/AutoML/HomeWork_5/mlflow_registry.db" \
  --host 0.0.0.0 \
  --port 5001
```

Браузер:

```text
http://localhost:5001
```

### Терминал 3 — Flask A/B Router

```bash
PYTHONPATH=src python app.py
```

Браузер / API:

```text
http://localhost:5000
```

Сервисы работают, пока открыты соответствующие терминалы и процессы не остановлены. Для остановки отдельного сервиса нажмите `Ctrl+C` в его терминале.

---

## 16. Графики для отчёта и презентации

Если в корне проекта присутствует скрипт `generate_charts.py`, графики можно создать так:

```bash
python generate_charts.py
```

Скрипт должен читать сохранённые отчёты из `reports/` и записывать PNG-файлы туда же. Перед запуском убедитесь, что `matplotlib` установлен в активном окружении:

```bash
python -c "import matplotlib; print(matplotlib.__version__)"
```

Планируемые графики для демонстрации:

1. PSI по признакам — показывает, что наибольший дрейф наблюдается у `age`.
2. Сравнение метрик Model A и Model B.
3. Confusion matrices обеих моделей.
4. Сравнение бизнес-показателей и стоимости ошибок.

Наличие `generate_charts.py` и PNG-файлов зависит от того, был ли отдельно добавлен комплект графиков в папку проекта.

---

## 17. Автоматические тесты

Тесты находятся в:

```text
tests/test_project.py
```

Запуск:

```bash
python -m unittest discover -s tests -v
```

Проверки охватывают ключевые элементы проекта, в том числе:

- наличие подготовленных файлов данных и моделей;
- размеры и структуру наборов данных;
- согласованность A/B-отчётов и MLflow Registry;
- наличие тестовых предсказаний;
- подготовку входных признаков;
- обработку отсутствующих и лишних признаков;
- распределение пользователей по группам;
- стабильное назначение одного пользователя в одну A/B-группу.

Последний зафиксированный успешный запуск: `13 tests`, `OK`.

---

## 18. Известные ограничения и важные оговорки

1. **Синтетический drift.** Изменение `age` и доли `Bad credit` создано специально для демонстрации мониторинга. Это не реальный production data stream.
2. **DAG оркестрирует не весь MLOps lifecycle.** Текущий `credit_drift_retraining` управляет drift-check и веткой CatBoost retraining. PyCaret, регистрация/продвижение модели и A/B evaluation выполняются отдельными модулями, а не как последовательные задачи одного DAG.
3. **Offline A/B вместо online A/B.** Обе модели оценены на общей тестовой выборке из 200 объектов. Результаты не являются выводом рандомизированного онлайн-эксперимента на реальных пользователях.
4. **Условные бизнес-затраты.** Стоимости FN=500 и FP=50 — учебные коэффициенты, а не реальные банковские потери.
5. **Небольшая тестовая выборка.** 200 наблюдений ограничивают статистическую мощность сравнения. Отсутствие значимости не доказывает эквивалентность моделей.
6. **Flask development server.** Встроенный сервер подходит для локальной демонстрации, но не для промышленной эксплуатации. Для production необходимы WSGI-сервер, аутентификация, безопасная конфигурация, мониторинг и управление доступом.
7. **Traffic split — целевой, а не гарантированно точный.** Хеш-бакеты реализуют заданные доли, но на малой выборке фактические числа запросов могут отличаться от 70/30 или 50/50.
8. **Конфигурация трафика в памяти.** После перезапуска Flask доли возвращаются к значению по умолчанию 70/30.
9. **Окружение хранится отдельно от проекта.** В текущей рабочей конфигурации проект находится на `/mnt/c/...`, а Python-окружение — в `/home/wilfred/projects/mlops_hw5/.venv`. При переносе проекта нужно либо сохранить этот путь, либо создать и настроить отдельное окружение, а затем проверить версии всех зависимостей.

---

## 19. Как объяснить проект на защите

Краткая последовательность демонстрации:

1. **Показать структуру проекта и WSL.** Объяснить, что команды выполняются в Ubuntu под WSL, код лежит на Windows-диске в `/mnt/c/...`, а используется существующее виртуальное окружение `/home/wilfred/projects/mlops_hw5/.venv`.
2. **Показать данные.** Объяснить классы Good/Bad credit и назначение train/reference/current/test.
3. **Показать Data Drift.** Открыть `reports/drift_report.json`: PSI для `age` равен 1.706509 при пороге 0.20.
4. **Показать Airflow.** Открыть `credit_drift_retraining`, Grid и логи задач. Объяснить выбор ветки retraining.
5. **Показать AutoML.** Открыть `automl_leaderboard.csv` и объяснить, почему LightGBM стал кандидатом по CV F1.
6. **Показать MLflow.** Открыть Experiments и Model Registry, показать версии CatBoost и PyCaret candidate и стадии Production/Staging.
7. **Показать Flask.** Открыть `/health`, `/config/traffic`, при необходимости продемонстрировать изменение traffic split и `/predict`.
8. **Показать A/B-отчёт.** Открыть `ab_test_report.json`, сравнить ML- и бизнес-метрики, объяснить McNemar p-value и paired t-test p-value.
9. **Объяснить решение.** CatBoost остаётся в Production, потому что его F1 выше, расчётная стоимость ошибок ниже, а статистически значимого преимущества кандидата не выявлено.
10. **Показать тесты.** Запустить `python -m unittest discover -s tests -v` и показать успешный результат.

---

## 20. Итог

В проекте реализованы отдельные компоненты учебного MLOps-процесса: подготовка данных, baseline CatBoost, PSI-мониторинг, Airflow DAG для контроля drift и retraining, PyCaret AutoML, MLflow Model Registry, Flask A/B Router, offline paired A/B evaluation, бизнес- и статистический анализ, применение решения к Registry и автоматические тесты.

По сохранённым результатам PSI обнаружил дрейф признака `age`. В offline A/B-сравнении на 200 тестовых примерах Model B показала более высокие Accuracy, Precision и ROC-AUC, однако Model A сохранила более высокие Recall и F1 и меньшую условную стоимость ошибок. McNemar exact test (`p = 0.64397`) и paired t-test для Log Loss (`p = 0.33724`) не выявили статистически значимых различий при уровне значимости 0.05.

Итоговое решение проекта: **CatBoost остаётся в Production, PyCaret/LightGBM candidate — в Staging**.
