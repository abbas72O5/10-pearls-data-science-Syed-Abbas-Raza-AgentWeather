"""Generate next-day forecasts and persist them to the forecast ledger."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from .. import config
from ..models.predict import build_forecast_rows
from ..store.hopsworks_client import (
    connect_feature_store,
    connect_model_registry,
    get_forecast_ledger_feature_group,
    get_weather_feature_group,
    insert_forecast_ledger,
    read_weather_history,
)

logger = logging.getLogger(__name__)


def run_forecast(
    feature_store: Any | None = None,
    model_registry: Any | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Generate hourly forecasts from champions and upsert the ledger records."""
    store = feature_store if feature_store is not None else connect_feature_store()
    weather_group = get_weather_feature_group(store)
    history = read_weather_history(weather_group)
    if history.empty:
        raise ValueError("Weather Feature Group has no rows available for forecasting")
    if "city" in history.columns:
        history = history.loc[history["city"] == config.CITY_NAME].copy()
    if history.empty:
        raise ValueError(
            f"Weather Feature Group has no rows for configured city {config.CITY_NAME!r}"
        )

    registry = model_registry if model_registry is not None else connect_model_registry()
    forecast_run_id = run_id or str(uuid.uuid4())
    rows, forecasts = build_forecast_rows(
        history=history,
        model_registry=registry,
        run_id=forecast_run_id,
    )
    ledger_group = get_forecast_ledger_feature_group(store)
    insert_forecast_ledger(rows, ledger_group)

    logger.info(
        "Persisted %d forecast rows for %s in run %s",
        len(rows),
        config.CITY_NAME,
        forecast_run_id,
    )
    return {
        "run_id": forecast_run_id,
        "city": config.CITY_NAME,
        "forecasts": forecasts,
        "ledger_rows": len(rows),
    }


if __name__ == "__main__":
    print(run_forecast())
