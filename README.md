# MLOps — Лабораторная работа 3. Тесты, валидация данных и непрерывная интеграция

Репозиторий продолжает проект из ЛР2 (`Bike Sharing` — почасовой прогноз аренд велосипедов). В этой работе добавлены декларативная валидация входных данных, автоматические тесты, модуль предсказания с HTTP-интерфейсом и пайплайн непрерывной интеграции (CI) в GitHub Actions.

## Что проверяется и зачем

- **Валидация данных (`src/schema.py`)** — схема Pandera описывает ожидаемые типы, допустимые диапазоны и отсутствие пропусков в исходной таблице. Проверка выполняется с `lazy=True` на входе этапа `prepare`, чтобы сразу собрать все нарушения (колонку, правило, значение и индекс строки) и остановить пайплайн до обучения на испорченных данных.
- **Модуль предсказания (`src/predict.py`)** — выносит инференс в отдельный CLI-модуль (поддерживает локальный файл `models/model.joblib` и загрузку модели из реестра MLflow по алиасу). Признаки строятся тем же кодом (`src.featurize.build`), что и при обучении, что исключает расхождение порядка и состава колонок.
- **HTTP-интерфейс (`src/api.py`)** — минимальный сервис на FastAPI с эндпоинтами `GET /health` и `POST /predict`. Входные данные валидируются через Pydantic (`Observation`), поэтому некорректные значения (например, час `hr > 23`) отклоняются с кодом `422` ещё до обращения к модели.
- **Непрерывная интеграция (`.github/workflows/ci.yml`)** — запускается на каждый `pull_request` и `push` в `main` и состоит из двух заданий:
  - `checks` — установка окружения строго из `uv.lock` (`uv sync --locked`), проверка линтером (`ruff check .`), проверка форматирования (`ruff format --check .`) и запуск тестов (`uv run pytest -q`).
  - `pipeline` — выполняется после `checks`: подтягивает данные из DagsHub (`dvc pull`), воспроизводит пайплайн (`dvc repro`), проверяет отсутствие неактуальных стадий (`dvc status`), выводит метрики в сводку запуска (`GITHUB_STEP_SUMMARY`) и публикует их комментарием к pull request.

## Состав тестов

Всего написано **11 тестов** в четырёх модулях (покрывают схему, подготовку признаков, инференс и HTTP-интерфейс):

| Файл | Тест | Что проверяет |
| :--- | :--- | :--- |
| `tests/test_schema.py` | `test_valid_frame_passes` | Корректная таблица проходит валидацию Pandera |
| `tests/test_schema.py` | `test_hour_out_of_range_is_rejected` | Значение `hr` вне диапазона `[0, 23]` вызывает `SchemaErrors` |
| `tests/test_schema.py` | `test_negative_target_is_rejected` | Отрицательное значение целевой переменной `cnt` отклоняется |
| `tests/test_featurize.py` | `test_leakage_columns_are_dropped` | Колонки-утечки (`casual`, `registered`) удаляются, цель остаётся последней |
| `tests/test_featurize.py` | `test_cyclic_hour_is_continuous` | Создаются `hr_sin` и `hr_cos`, выполняется $\sin^2 + \cos^2 = 1$ |
| `tests/test_featurize.py` | `test_time_split_keeps_order` | Разбиение по времени не перемешивает прошлое и будущее |
| `tests/test_predict.py` | `test_columns_match_model_order` | Порядок и состав колонок совпадают с ожидаемым моделью |
| `tests/test_predict.py` | `test_missing_feature_becomes_empty_column` | Отсутствующий признак добавляется пустой колонкой (`NaN`) |
| `tests/test_api.py` | `test_health` | `GET /health` возвращает `200` и `{"status": "ok"}` |
| `tests/test_api.py` | `test_predict_returns_one_number_per_record` | `POST /predict` возвращает по одному неотрицательному прогнозу на запись |
| `tests/test_api.py` | `test_invalid_hour_is_rejected` | Некорректный час (`hr=42`) отклоняется с HTTP `422` |

Тесты в `tests/test_api.py` используют `TestClient` (без запуска сервера) и автоматически пропускаются, если файл `models/model.joblib` отсутствует — это позволяет CI оставаться зелёным на чистой машине без данных.

## Пример отправки сломанного теста
<img width="1229" height="821" alt="image" src="https://github.com/user-attachments/assets/6ceff1b1-0918-453d-8560-f289b4ba9eef" />
<img width="1212" height="535" alt="image" src="https://github.com/user-attachments/assets/199359f7-09ec-4eed-9358-97e9087af39f" />

## Проверка схемы на испорченных данных

При передаче в `validate_raw` таблицы с некорректным часом (`hr = 42` в строке `0`) и отрицательной целью (`cnt = -7` в строке `1`) Pandera с `lazy=True` формирует таблицу всех нарушений (`err.failure_cases`):

```text
schema_context column                       check  check_number  failure_case  index
        Column     hr             in_range(0, 23)             0            42      0
        Column    cnt greater_than_or_equal_to(0)             0            -7      1


