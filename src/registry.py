"""Реестр моделей: python -m src.registry register | promote"""

from __future__ import annotations

import argparse

from mlflow import MlflowClient, register_model
from mlflow.exceptions import MlflowException

from src.tracking import MODEL_URI_FILE
from src.utils import get_logger, load_params

log = get_logger("registry")


def register(name: str) -> None:
    uri = MODEL_URI_FILE.read_text(encoding="utf-8").strip()
    version = register_model(uri, name)
    MlflowClient().set_registered_model_alias(name, "challenger", version.version)
    log.info("зарегистрирована версия %s, алиас challenger", version.version)


def promote(name: str, metric: str) -> None:
    """Метрика должна быть «чем больше, тем лучше» (у нас r2)."""
    client = MlflowClient()
    new = client.get_model_version_by_alias(name, "challenger")
    new_value = client.get_run(new.run_id).data.metrics[metric]
    try:
        old = client.get_model_version_by_alias(name, "champion")
    except MlflowException:
        client.set_registered_model_alias(name, "champion", new.version)
        log.info("champion не был задан: им становится версия %s", new.version)
        return
    old_value = client.get_run(old.run_id).data.metrics[metric]
    better = new_value > old_value
    if better:
        client.set_registered_model_alias(name, "champion", new.version)
    log.info(
        "%s: challenger v%s = %.4f, champion v%s = %.4f -> %s",
        metric,
        new.version,
        new_value,
        old.version,
        old_value,
        "продвигаем" if better else "оставляем прежнего",
    )


def main() -> None:
    cfg = load_params()["mlflow"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "promote"])
    action = parser.parse_args().action
    if action == "register":
        register(cfg["model_name"])
    else:
        promote(cfg["model_name"], cfg["primary_metric"])


if __name__ == "__main__":
    main()
