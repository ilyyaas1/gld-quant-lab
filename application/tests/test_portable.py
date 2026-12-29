"""Tests d'utilisation lorsque les dépendances ML natives sont bloquées."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from src.models.engine import FeatureScaler, NumpyRidge


def test_ridge_and_scaler():
    x = np.array([[0.0, 5], [2, 5], [4, 5]])
    scaled = FeatureScaler().fit(x).transform(x)
    assert np.isfinite(scaled).all()
    assert np.allclose(scaled.std(axis=0), [1.0, 0.0])
    # Pente de Ridge = 16 / (8 + 2) pour ces données centrées.
    model = NumpyRidge(2.0).fit(x, [1, 5, 9])
    assert np.allclose(model.coef_, [1.6, 0.0])
    assert np.isclose(model.intercept_, 1.8)


def test_cached_models_without_native_ml():
    code = """
import sys

class BlockML:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'sklearn', 'torch', 'prophet', 'xgboost', 'statsmodels', 'arch'}:
            raise ImportError('Application Control simulation: ' + fullname)

sys.meta_path.insert(0, BlockML())
from src.common import DEMO
from src.data.market import read_prices
from src.models.engine import MODELS, DEFAULT, build, fit_model
from src.ui import expert, RISK_OPTIONS
from src.experiments import train

data = read_prices(DEMO)
ranking, _, _, _, problems = train(data, DEFAULT, MODELS, RISK_OPTIONS)
assert not problems, problems
assert len(ranking) == len(MODELS) * len(RISK_OPTIONS)
assert callable(expert)
pred, _, _, _, _ = fit_model('Ridge', build(data, DEFAULT), DEFAULT)
assert pred.mu.notna().all()
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1]
    )
