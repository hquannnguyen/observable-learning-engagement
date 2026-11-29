"""Smoke & contract tests for ReviewedEnsemblePredictor integration."""
from __future__ import annotations

import numpy as np
import pytest

from src.models.reviewed_ensemble import (
    BLEND_FULL50,
    DEFAULT_ENSEMBLE_DIR,
    ENSEMBLE_MODES,
    REVIEWED_CLASSWISE_V2,
    ReviewedEnsemblePredictor,
)


@pytest.mark.parametrize("mode", ENSEMBLE_MODES)
def test_reviewed_ensemble_predictor_all_modes(mode: str) -> None:
    if not (DEFAULT_ENSEMBLE_DIR / "linear_aggregate.joblib").is_file():
        pytest.skip("Ensemble assets not present locally")
    predictor = ReviewedEnsemblePredictor(mode=mode)
    x = np.zeros((4, 40, 94), dtype=np.float32)
    x[:, :, 77:] = 1.0
    probs = predictor.probabilities(x)
    assert probs.shape == (4, 3)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-5)


def test_reviewed_ensemble_rejects_bad_shape() -> None:
    if not (DEFAULT_ENSEMBLE_DIR / "linear_aggregate.joblib").is_file():
        pytest.skip("Ensemble assets not present locally")
    predictor = ReviewedEnsemblePredictor(mode=REVIEWED_CLASSWISE_V2)
    with pytest.raises(ValueError):
        predictor.probabilities(np.zeros((2, 40, 77), dtype=np.float32))
    assert BLEND_FULL50 in ENSEMBLE_MODES
