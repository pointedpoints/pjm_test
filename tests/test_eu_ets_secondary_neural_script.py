from __future__ import annotations

from typing import Any


def test_carbon_neural_builder_supports_nhits_and_nbeatsx(monkeypatch) -> None:
    import pjm_forecast.eu_ets_secondary_nhits as module

    class FakeNHITSModel:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.name = kwargs["name"]
            self.hist_exog_list = kwargs["hist_exog_list"]
            self.futr_exog_list = kwargs["futr_exog_list"]

    class FakeNBEATSxModel(FakeNHITSModel):
        pass

    monkeypatch.setattr(module, "NHITSModel", FakeNHITSModel)
    monkeypatch.setattr(module, "NBEATSxModel", FakeNBEATSxModel)

    config = module.CarbonNeuralConfig(
        model_family="nbeatsx",
        hist_exog_columns=("last_auction_price_vwap", "power_da_de_lu_mean_lag1"),
        futr_exog_columns=("dayofweek_sin",),
        max_steps=1,
    )

    model = module.build_carbon_neural_model(config)

    assert isinstance(model, FakeNBEATSxModel)
    assert model.name == "nbeatsx"
    assert model.hist_exog_list == ["last_auction_price_vwap", "power_da_de_lu_mean_lag1"]
    assert model.futr_exog_list == ["dayofweek_sin"]


def test_carbon_neural_builder_passes_quantile_options(monkeypatch) -> None:
    import pjm_forecast.eu_ets_secondary_nhits as module

    captured = {}

    class FakeNBEATSxModel:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.name = kwargs["name"]
            self.hist_exog_list = kwargs["hist_exog_list"]
            self.futr_exog_list = kwargs["futr_exog_list"]

    monkeypatch.setattr(module, "NBEATSxModel", FakeNBEATSxModel)

    config = module.CarbonNeuralConfig(
        model_family="nbeatsx",
        loss_name="mqloss",
        quantiles=(0.1, 0.5, 0.9),
        quantile_weights=(1.0, 1.0, 1.0),
        monotonicity_penalty=0.05,
        max_steps=1,
    )

    module.build_carbon_neural_model(config)

    assert captured["loss_name"] == "mqloss"
    assert captured["quantiles"] == [0.1, 0.5, 0.9]
    assert captured["quantile_weights"] == [1.0, 1.0, 1.0]
    assert captured["monotonicity_penalty"] == 0.05


def test_neural_script_loads_selected_power_features(tmp_path) -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import load_selected_power_hist_exog

    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        '{"recommended_usage": {"hist_exog_add": ["power_da_de_lu_mean_lag1"]}}',
        encoding="utf-8",
    )

    assert load_selected_power_hist_exog(selection_path) == ["power_da_de_lu_mean_lag1"]


def test_parse_quantile_list_accepts_comma_values() -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import parse_quantile_list

    assert parse_quantile_list("0.1,0.5,0.9") == (0.1, 0.5, 0.9)


def test_parse_positive_float_list_accepts_weights() -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import parse_positive_float_list

    assert parse_positive_float_list("1,0.5,2") == (1.0, 0.5, 2.0)


def test_neural_script_defaults_to_current_stooq_ck_f_input() -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import DEFAULT_INPUT

    assert DEFAULT_INPUT.name == "eua_futures_stooq_ck_f_neuralforecast_auction_exog_model_ready_2019_2026.csv"


def test_neural_script_adds_ohlcv_hist_exog_for_ohlcv_feature_set() -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import hist_exog_for_feature_set

    columns = hist_exog_for_feature_set("auction_ohlcv", ["power_da_de_lu_mean_lag1"])

    assert "origin_high_low_range" in columns
    assert "last_auction_price_vwap" in columns
    assert "power_da_de_lu_mean_lag1" in columns
