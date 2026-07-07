from __future__ import annotations

import torch

from pjm_forecast.models.directional_losses import build_directional_mae_loss


def test_directional_mae_penalizes_wrong_direction_with_same_absolute_error() -> None:
    loss = build_directional_mae_loss(direction_weight=1.0, direction_scale=1.0)
    y_insample = torch.tensor([[[10.0]], [[10.0]]])
    y = torch.tensor([[[11.0]], [[11.0]]])
    same_mae_correct_direction = torch.tensor([[[10.5]], [[10.5]]])
    same_mae_wrong_direction = torch.tensor([[[11.5]], [[9.5]]])

    correct_loss = loss(y=y, y_hat=same_mae_correct_direction, y_insample=y_insample)
    wrong_loss = loss(y=y, y_hat=same_mae_wrong_direction, y_insample=y_insample)

    assert wrong_loss > correct_loss


def test_directional_mae_rejects_missing_y_insample() -> None:
    loss = build_directional_mae_loss(direction_weight=0.2, direction_scale=1.0)

    try:
        loss(y=torch.tensor([[[1.0]]]), y_hat=torch.tensor([[[1.0]]]))
    except ValueError as exc:
        assert "y_insample" in str(exc)
    else:
        raise AssertionError("Expected missing y_insample to fail.")
