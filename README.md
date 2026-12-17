# ЛР1. Воспроизводимый проект: Bike Sharing (вариант 1)

## Постановка задачи
Регрессия: предсказание числа аренд велосипедов за час (`cnt`) по погодным,
календарным и временным признакам. Источник — UCI Bike Sharing Dataset.

## Структура
- `src/` — этапы обработки и обучения;
- `notebooks/` — рабочий ноутбук Colab;
- `tests/` — автоматические проверки;
- `data/` — исходные и обработанные данные (содержимое управляется DVC);
- `models/` — обученная модель;
- `reports/` — метрики и данные для графика;
- `params.yaml` — параметры проекта;
- `dvc.yaml` — граф зависимостей.

## Воспроизведение
1. Установить зависимости из `uv.lock`.
2. Настроить секреты Colab и DVC remote.
3. Выполнить `dvc pull`.
4. Выполнить `dvc repro`.
5. Посмотреть `reports/metrics.json`.

## Версии данных
- `data-2011`: записи за 2011 год.
- `data-2012`: записи за 2011–2012 годы.

Для возврата к версии:
```bash
git checkout data-2011
dvc checkout
dvc repro
```

## Метрики
После выполнения пайплайна метрики находятся в `reports/metrics.json`.

## ЛР2. Эксперименты и реестр моделей

Эксперимент: [bike-sharing в MLflow](https://dagshub.com/Ryan1NC/mlpos-lab1.mlflow).
Данные: 2011 год, разбиение по времени.

| № | Модель | Деревья / глубина / лист | R² | MAE | RMSE | Время, с |
|---|---|---|---|---|---|---|
| 1 | random_forest | 300 / 16 / 2 | 0.7912 | 35.75 | 54.57 | 64 |
| 2 | random_forest | 600 / 24 / 1 | 0.7883 | 35.93 | 54.94 | 86 |
| 3 | gradient_boosting | 300 / 3 / 2 | 0.7707 | 39.90 | 57.18 | 31 |
| 4 | gradient_boosting | 500 / 4 / 2 | 0.8066 | 35.07 | 52.51 | 32 |
| 5 | gradient_boosting | 800 / 5 / 4 | 0.7883 | 36.15 | 54.93 | 40 |

![Сравнение запусков](docs/lr2_compare.png)

| Алиас | Версия | Модель | R² |
|---|---|---|---|
| champion | 1 | gradient_boosting 800/5/4 | 0.9116 |
| challenger | 5 | gradient_boosting 300/3/2 | 0.7707 |

**Выбор модели.** Лучший R² (0.8066) и MAE 35.07 у gradient_boosting
(500 / 4 / 2).
Слабейший вариант — gradient_boosting с R² 0.7707.

## ЛР3. Тесты, валидация данных и CI

### Что проверяется и зачем
- **Схема данных (`src/schema.py`)**: Pandera проверяет типы, диапазоны, обязательность и отсутствие пропусков с `lazy=True` на входе этапа `prepare`.
- **Модуль предсказания (`src/predict.py`)**: единая точка загрузки модели и построения признаков (идентично пайплайну).
- **HTTP-интерфейс (`src/api.py`)**: FastAPI с эндпоинтами `GET /health` и `POST /predict` и валидацией входа через Pydantic.
- **CI (`.github/workflows/ci.yml`)**:
  - `checks`: `uv sync --locked`, `ruff check .`, `ruff format --check .`, `pytest -q`.
  - `pipeline`: `dvc pull`, `dvc repro`, `dvc status`, вывод метрик в сводку запуска и комментарием в PR.

### Состав тестов (11 тестов в 4 файлах)
- `tests/test_schema.py`: `test_valid_frame_passes`, `test_hour_out_of_range_is_rejected`, `test_negative_target_is_rejected`
- `tests/test_featurize.py`: `test_leakage_columns_are_dropped`, `test_cyclic_hour_is_continuous`, `test_time_split_keeps_order`
- `tests/test_predict.py`: `test_columns_match_model_order`, `test_missing_feature_becomes_empty_column`
- `tests/test_api.py`: `test_health`, `test_predict_returns_one_number_per_record`, `test_invalid_hour_is_rejected`

### Проверка работы CI
- Ссылка на успешный запуск CI: _<вставить ссылку на Actions>_
- Pull request с комментарием о метриках: _<вставить ссылку/скриншот PR>_
- Опыт с намеренно сломанным тестом: _<краткое описание: сломан тест -> красный CI -> слияние заблокировано -> исправление -> зелёный CI>_
