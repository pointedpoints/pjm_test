from __future__ import annotations

from typing import Any


def build_directional_mae_loss(*, direction_weight: float, direction_scale: float) -> Any:
    """Build a NeuralForecast-compatible point loss with a directional penalty."""
    if direction_weight < 0.0:
        raise ValueError("direction_weight must be >= 0.")
    if direction_scale <= 0.0:
        raise ValueError("direction_scale must be > 0.")

    import torch  # type: ignore
    from neuralforecast.losses.pytorch import BasePointLoss  # type: ignore

    class DirectionalMAELoss(BasePointLoss):
        def __init__(self) -> None:
            super().__init__(horizon_weight=None, outputsize_multiplier=1, output_names=[""])
            self.direction_weight = float(direction_weight)
            self.direction_scale = float(direction_scale)

        def __call__(
            self,
            y: Any,
            y_hat: Any,
            mask: Any | None = None,
            y_insample: Any | None = None,
        ) -> Any:
            if y_insample is None:
                raise ValueError("DirectionalMAELoss requires y_insample to compute forecast-origin direction.")
            origin = y_insample[:, -1:, :]
            price_losses = torch.abs(y - y_hat)
            weights = self._compute_weights(y=y, mask=mask)
            weighted_price_loss = _weighted_mean(price_losses, weights)
            if self.direction_weight == 0.0:
                return weighted_price_loss

            actual_delta = y - origin
            predicted_delta = y_hat - origin
            actual_sign = torch.sign(actual_delta)
            direction_mask = (actual_sign != 0.0).to(weights.dtype)
            direction_weights = weights * direction_mask
            if torch.sum(direction_weights) <= 0.0:
                return weighted_price_loss

            signed_margin = actual_sign * predicted_delta / self.direction_scale
            direction_losses = torch.nn.functional.softplus(-signed_margin)
            weighted_direction_loss = _weighted_mean(direction_losses, direction_weights)
            return weighted_price_loss + self.direction_weight * weighted_direction_loss

    return DirectionalMAELoss()


def _weighted_mean(losses: Any, weights: Any) -> Any:
    denominator = weights.sum().clamp_min(1.0)
    return (losses * weights).sum() / denominator
