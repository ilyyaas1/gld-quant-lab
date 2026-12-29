import numpy as np
import pandas as pd
import pytest

from src.common import DEMO
from src.data.market import audit, next_session, read_prices
from src.experiments import exp_folder, read_frame, train
from src.models.engine import ADVANCED, DEFAULT, build, monthly_forecasts, optimize
from src.risk.engine import FAMILIES, LAWS, measures, variance
from src.trading import portfolio as pf


@pytest.fixture(scope="module")
def data():
    return read_prices(DEMO)


@pytest.fixture(scope="module")
def demo(data):
    return train(data, DEFAULT, ADVANCED, [(f, l, 1, 1) for f in FAMILIES for l in LAWS])


def test_ohlcv(data):
    subset = data.tail(6).reset_index()
    subset.loc[1, "Close"] = subset.loc[1, "High"] + 2
    clean, bad, info = audit(pd.concat([subset, subset.iloc[[-1]]]))
    assert len(clean) == 5 and len(bad) == 2 and len(info["manquantes"]) == 1
    assert clean.index.is_unique


def test_calendar():
    assert next_session("2024-07-03") == pd.Timestamp("2024-07-05")


def test_no_future_inputs(data):
    cutoff = data.index[-125]
    changed = data.copy()
    changed.loc[cutoff:, "Close"] *= 1.01
    a, b = build(data, DEFAULT), build(changed, DEFAULT)
    assert np.allclose(
        a.loc[cutoff, DEFAULT["features"]].astype(float),
        b.loc[cutoff, DEFAULT["features"]].astype(float),
    )
    assert a.at[cutoff, "real"] != b.at[cutoff, "real"]
    assert a.index[-1] > data.index[-1] and pd.isna(a.real.iloc[-1])


def test_demo(demo):
    ranking, risk, _, params, issues = demo
    assert len(ranking) == 36 and not issues
    assert (risk.ES >= risk.VaR).all() and (risk.sigma > 0).all()
    other = measures(risk, params.get("nu"), 99)
    assert (other.VaR > risk.VaR).all()
    assert (risk.index > risk.decision).all()


def test_garch_uses_previous_errors(data):
    frame = read_frame(exp_folder(data, DEFAULT) / "RNN/returns.csv")
    a, _ = variance(frame, DEFAULT, "GARCH", "Student", 1, 1)
    cutoff = a.index[-8]
    frame.loc[cutoff:, "real"] += 4
    b, _ = variance(frame, DEFAULT, "GARCH", "Student", 1, 1)
    assert np.allclose(a.loc[:cutoff, "sigma"], b.loc[:cutoff, "sigma"])


def test_cash_and_costs(data, demo):
    risk = demo[1].dropna().iloc[-70:]
    for method in [pf.CASH, pf.HOLD, pf.DYNAMIC, pf.FIXED]:
        journal = pf.simulate(data, risk, pf.BASE_RULE, method)
        assert (journal.Liquidités >= -1e-6).all() and (journal.Parts >= 0).all()
        assert journal.Exposition.max() <= 100 + 1e-7
        if method == pf.CASH:
            assert (journal.Capital == 100000).all()
        if method == pf.HOLD:
            assert (journal.Quantité != 0).sum() == 1 and journal.Commission.sum() > 0


def test_no_overnight_gain_before_entry():
    row = dict(decision="2024-05-01", mu=0.7, VaR=2.0, ES=3.0, sigma=1.0)
    state, record = pf.transact(
        pf.initial(), "2024-05-02", row, 200, 200, 100, pf.FIXED, pf.BASE_RULE
    )
    assert state["qty"] == 250
    assert state["value"] == pytest.approx(100000 - record["Commission"] - record["Glissement"])


def test_paper_replay(data, demo, tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "paper_file", lambda mode: tmp_path / "paper.json")
    for day in demo[1].dropna().index[-5:]:
        args = ("demo", data, demo[1], pf.BASE_RULE, pf.DYNAMIC, "ABC", day)
        assert pf.advance(*args) == pf.advance(*args)
    assert len(pf.read_json(tmp_path / "paper.json")["journal"]) == 5


def test_walk_forward(data):
    cfg = dict(DEFAULT, monthly=True, trials=2)
    frame = build(data, cfg)
    params, first, trials = optimize("Ridge", frame, cfg)
    rolling = monthly_forecasts("Ridge", frame, params, first)[0]
    assert len(trials) == 2 and rolling.index.equals(first[0].index)
    assert np.isfinite(rolling.mu).all()
