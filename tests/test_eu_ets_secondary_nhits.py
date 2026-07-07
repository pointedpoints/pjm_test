from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pjm_forecast.eu_ets_secondary_nhits import (
    CarbonNHITSConfig,
    build_nbeatsx_model,
    build_nhits_model,
    make_regular_neuralforecast_frame,
    predict_carbon_split,
    training_frame_for_split,
)


def _carbon_frame() -> pd.DataFrame:
    actual_dates = [
        "2024-01-02",
        "2024-01-03",
        "2024-01-05",
        "2024-01-08",
        "2024-01-09",
        "2024-01-10",
        "2024-01-11",
        "2024-01-12",
        "2024-01-15",
        "2024-01-16",
        "2024-01-17",
        "2024-01-18",
    ]
    rows = []
    for index, ds in enumerate(pd.to_datetime(actual_dates)):
        rows.append(
            {
                "unique_id": "EU_ETS_EUA_SECONDARY_ICE_CLOSEST_DEC_PROXY",
                "ds": ds,
                "y": 50.0 + index,
                "split": "train" if index < 6 else "validation" if index < 9 else "test",
                "auction_today": int(index % 2 == 0),
                "auction_events": int(index % 2 == 0),
                "auction_price_vwap_today": 49.0 + index,
                "auction_volume_today_tco2": 1000.0 + index,
                "auction_cover_ratio_today": 2.0,
                "last_auction_price_vwap": 49.0 + index,
                "last_auction_volume_tco2": 1000.0,
                "last_auction_cover_ratio": 2.0,
                "days_since_last_auction_calendar": float(index % 3),
                "days_since_last_auction_trading": float(index % 3),
                "auction_count_roll5": 2.0,
                "auction_volume_roll5_tco2": 2000.0,
                "auction_price_vwap_roll5_mean": 49.0 + index,
                "auction_cover_ratio_roll5_mean": 2.0,
                "dayofweek_sin": 0.0,
                "dayofweek_cos": 1.0,
                "month_sin": 0.5,
                "month_cos": 0.5,
                "is_month_start": int(ds.day == 1),
                "is_month_end": int(ds.is_month_end),
                "futr_auction_h1": 1,
                "futr_auction_h2": 0,
                "futr_auction_h3": 1,
                "futr_auction_h4": 0,
                "futr_auction_h5": 1,
                "futr_auction_volume_h1_tco2": 1000.0,
                "futr_auction_volume_h2_tco2": 0.0,
                "futr_auction_volume_h3_tco2": 1000.0,
                "futr_auction_volume_h4_tco2": 0.0,
                "futr_auction_volume_h5_tco2": 1000.0,
                "futr_auction_count_next5": 3.0,
                "futr_auction_volume_next5_tco2": 3000.0,
                "has_next_auction_within5": 1,
                "days_to_next_auction_trading_within5": 1.0,
            }
        )
    return pd.DataFrame(rows)


class EchoFutureModel:
    name = "echo_future"
    supports_fitted_snapshot = True

    def __init__(self) -> None:
        self.fit_rows = 0
        self.train_end: pd.Timestamp | None = None

    def fit(self, train_df: pd.DataFrame) -> None:
        self.fit_rows = len(train_df)
        self.train_end = pd.Timestamp(train_df["ds"].iloc[-1])

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.DataFrame:
        del history_df
        return pd.DataFrame({"ds": future_df["ds"].to_numpy(), "y_pred": np.arange(len(future_df), dtype=float)})

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, path: Path) -> "EchoFutureModel":
        del path
        return cls()


def test_make_regular_neuralforecast_frame_preserves_actual_dates_and_uses_contiguous_model_dates() -> None:
    regular = make_regular_neuralforecast_frame(_carbon_frame())

    assert regular["actual_ds"].tolist() == _carbon_frame()["ds"].tolist()
    assert regular["ds"].tolist() == list(pd.date_range("2000-01-01", periods=len(regular), freq="D"))


def test_training_frame_for_test_uses_train_and_validation_only() -> None:
    regular = make_regular_neuralforecast_frame(_carbon_frame())

    validation_train = training_frame_for_split(regular, split="validation")
    test_train = training_frame_for_split(regular, split="test")

    assert validation_train["split"].unique().tolist() == ["train"]
    assert test_train["split"].unique().tolist() == ["train", "validation"]
    assert test_train["actual_ds"].max() == pd.Timestamp("2024-01-15")


def test_build_nhits_model_accepts_selected_hist_exog_columns() -> None:
    class FakeNHITSModel:
        def __init__(self, **kwargs: Any) -> None:
            self.hist_exog_list = kwargs["hist_exog_list"]
            self.futr_exog_list = kwargs["futr_exog_list"]

    import pjm_forecast.eu_ets_secondary_nhits as module

    original = module.NHITSModel
    module.NHITSModel = FakeNHITSModel  # type: ignore[assignment]
    try:
        config = CarbonNHITSConfig(
            hist_exog_columns=("last_auction_price_vwap", "power_da_de_lu_mean_lag1"),
            futr_exog_columns=("dayofweek_sin",),
        )

        model = build_nhits_model(config)
    finally:
        module.NHITSModel = original

    assert model.hist_exog_list == ["last_auction_price_vwap", "power_da_de_lu_mean_lag1"]
    assert model.futr_exog_list == ["dayofweek_sin"]


def test_build_nhits_model_passes_directional_loss_config() -> None:
    class FakeNHITSModel:
        def __init__(self, **kwargs: Any) -> None:
            self.loss_name = kwargs["loss_name"]
            self.direction_loss_weight = kwargs["direction_loss_weight"]
            self.direction_loss_scale = kwargs["direction_loss_scale"]

    import pjm_forecast.eu_ets_secondary_nhits as module

    original = module.NHITSModel
    module.NHITSModel = FakeNHITSModel  # type: ignore[assignment]
    try:
        config = CarbonNHITSConfig(
            loss_name="directional_mae",
            direction_loss_weight=0.25,
            direction_loss_scale=2.0,
        )

        model = build_nhits_model(config)
    finally:
        module.NHITSModel = original

    assert model.loss_name == "directional_mae"
    assert model.direction_loss_weight == 0.25
    assert model.direction_loss_scale == 2.0


def test_build_nbeatsx_model_passes_directional_loss_config() -> None:
    class FakeNBEATSxModel:
        def __init__(self, **kwargs: Any) -> None:
            self.loss_name = kwargs["loss_name"]
            self.direction_loss_weight = kwargs["direction_loss_weight"]
            self.direction_loss_scale = kwargs["direction_loss_scale"]

    import pjm_forecast.eu_ets_secondary_nhits as module

    original = module.NBEATSxModel
    module.NBEATSxModel = FakeNBEATSxModel  # type: ignore[assignment]
    try:
        config = CarbonNHITSConfig(
            model_family="nbeatsx",
            loss_name="directional_mae",
            direction_loss_weight=0.15,
            direction_loss_scale=1.5,
        )

        model = build_nbeatsx_model(config)
    finally:
        module.NBEATSxModel = original

    assert model.loss_name == "directional_mae"
    assert model.direction_loss_weight == 0.15
    assert model.direction_loss_scale == 1.5

def test_predict_carbon_split_maps_model_dates_back_to_target_dates_and_horizons() -> None:
    regular = make_regular_neuralforecast_frame(_carbon_frame())
    model = EchoFutureModel()
    model.fit(training_frame_for_split(regular, split="validation"))

    predictions = predict_carbon_split(
        model,
        regular,
        split="validation",
        horizon=2,
        model_name="nhits_secondary_h2",
        seed=7,
        max_origins=1,
    )

    assert predictions["origin_ds"].tolist() == [pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-11")]
    assert predictions["target_ds"].tolist() == [pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-15")]
    assert predictions["ds"].tolist() == predictions["target_ds"].tolist()
    assert predictions["horizon"].tolist() == [1, 2]
    assert predictions["origin_y"].tolist() == [56.0, 56.0]
    assert predictions["y"].tolist() == [57.0, 58.0]
    assert predictions["y_pred"].tolist() == [0.0, 1.0]
    assert predictions["train_rows"].eq(7).all()


def test_predict_carbon_split_expands_quantile_rows() -> None:
    class FakeQuantileModel:
        h = 2
        freq = "D"
        hist_exog_list: list[str] = []
        futr_exog_list: list[str] = []

        def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.DataFrame:
            del history_df
            rows = []
            for ds in future_df["ds"]:
                for quantile, offset in [(0.1, -1.0), (0.5, 0.0), (0.9, 1.0)]:
                    rows.append({"ds": ds, "quantile": quantile, "y_pred": 100.0 + offset})
            return pd.DataFrame(rows)

    frame = pd.DataFrame(
        {
            "unique_id": ["EUA"] * 5,
            "actual_ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "ds": pd.date_range("2000-01-01", periods=5, freq="D"),
            "split": ["train", "test", "test", "test", "test"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )

    predictions = predict_carbon_split(
        FakeQuantileModel(),
        frame,
        split="test",
        horizon=2,
        model_name="fake_quantile",
        seed=7,
        max_origins=1,
    )

    assert len(predictions) == 6
    assert predictions["horizon"].tolist() == [1, 1, 1, 2, 2, 2]
    assert predictions["quantile"].tolist() == [0.1, 0.5, 0.9, 0.1, 0.5, 0.9]
    assert predictions["y"].tolist() == [12.0, 12.0, 12.0, 13.0, 13.0, 13.0]
