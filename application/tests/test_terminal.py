from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.trading import orders as o
from src.trading.portfolio import BASE_RULE, FIXED
from src.common import read_json


def signal(prev, day, mu=0.25):
    row = pd.Series(dict(decision=pd.Timestamp(prev), mu=mu, VaR=1.5, ES=2.0, sigma=1))
    return o.snapshot(
        row,
        pd.Timestamp(day),
        dict(
            mode="Expert", level=95, label="Ridge", method=FIXED, rule=BASE_RULE.copy()
        ),
    )


@pytest.fixture
def sample():
    dates = ["2026-11-25", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]
    prices = pd.DataFrame(
        {"Open": [100, 105, 120, 110, 115], "Close": [102, 111, 109, 110, 120]},
        index=pd.to_datetime(dates),
    )
    return prices, [signal(a, b) for a, b in zip(dates, dates[1:])]


def test_us_holiday_dst():
    w = o.hours("2026-11-25", "2026-11-27")
    assert w.close.tz_convert(o.NY).hour == 13
    assert w.ready == pd.Timestamp("2026-11-27 18:20Z")
    assert not w.editable(w.start - pd.Timedelta(seconds=1))
    assert w.editable(w.start)
    assert w.editable(w.cutoff - pd.Timedelta(seconds=1))
    assert not w.editable(w.cutoff)
    assert o.hours("2026-03-06", "2026-03-09").opening.hour == 13
    assert o.hours("2026-03-05", "2026-03-06").opening.hour == 14
    # Vérifier le passage à l’heure d’hiver américaine sans imposer de décalage au Maroc.
    assert o.hours("2026-10-30", "2026-11-02").opening == pd.Timestamp(
        "2026-11-02T14:30Z"
    )
    assert o.hours("2026-10-29", "2026-10-30").opening == pd.Timestamp(
        "2026-10-30T13:30Z"
    )
    for date in ["2026-01-15", "2026-03-06", "2026-11-02"]:
        t = pd.Timestamp(date + "T14:30Z")
        assert (
            t.tz_convert(o.MA).isoformat()
            == t.to_pydatetime().astimezone(ZoneInfo("Africa/Casablanca")).isoformat()
        )
    for invalid in ["2026-11-26", "2026-11-28", "2026-11-30"]:
        with pytest.raises(ValueError):
            o.hours("2026-11-25", invalid)


def test_manual(tmp_path, sample):
    p = tmp_path / "demo.json"
    prices, (a, b, c, d) = sample
    book = o.create(p, a, False, False)
    with pytest.raises(ValueError):
        o.settle(p, book, a, prices, "sell", 1)
    with pytest.raises(ValueError):
        o.settle(p, book, a, prices, "buy", 100001)
    first = o.settle(p, book, a, prices, "buy", 1050)
    assert first["state"]["qty"] == 9  # la dixième part dépasse le budget frais inclus
    with pytest.raises(ValueError):
        o.settle(p, book, a, prices, "buy", 1050)
    held = o.settle(p, first, b, prices, "reject")
    assert held["state"]["qty"] == 9 and held["state"]["cash"] == first["state"]["cash"]
    sold = o.settle(p, held, c, prices, "sell", 4)
    assert sold["state"]["qty"] == 5 and sold["journal"][-1]["Quantité"] == -4
    d["row"]["mu"] = -1
    closed = o.settle(p, sold, d, prices, "accept")
    assert closed["state"]["qty"] == 0 and closed["state"]["basis"] == 0


def test_queue_and_settlement(tmp_path, sample):
    prices, (a, b, c, d) = sample
    p = tmp_path / "live.json"
    w = o.hours(a["decision"], a["day"])
    book = o.create(p, a, True, False, w.start)
    book = o.change(p, book, a, "buy", 2000, w.start)
    book = o.change(p, book, a, "skip", 0, w.start)
    assert book["pending"]["order"]["action"] == "skip"
    book = o.change(p, book, a, "buy", 1050, w.cutoff - pd.Timedelta(seconds=1))
    with pytest.raises(ValueError):
        o.change(p, book, a, "reject", 0, w.cutoff)
    with pytest.raises(ValueError):
        o.settle(p, book, a, prices, following=b, now=w.close)
    with pytest.raises(ValueError):
        o.settle(p, book, a, prices.iloc[:1], following=b, now=w.ready)
    assert read_json(p) == book
    first = o.settle(p, book, a, prices, following=b, now=w.ready)
    assert first["state"]["qty"] == 9
    w2 = o.hours(b["decision"], b["day"])
    put = o.change(p, first, b, "sell", 9, w2.start)
    with pytest.raises(ValueError):
        o.change(p, put, b, "sell", 4, w2.opening)
    done = o.settle(p, put, b, prices, following=c, now=w2.ready)
    assert done["state"]["qty"] == 0
    with pytest.raises(ValueError):
        o.settle(p, put, b, prices, following=c, now=w2.ready)


def test_late_auto_skips(tmp_path, sample):
    prices, (a, b, c, d) = sample
    p = tmp_path / "live.json"
    book = o.create(p, a, True, True, o.hours(a["decision"], a["day"]).start)
    result = o.settle(
        p, book, a, prices, following=b, now=o.hours(b["decision"], b["day"]).opening
    )
    assert result["pending"]["order"]["action"] == "skip"
    assert result["state"]["qty"] > 0


def test_interface(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import src.trading.portfolio as pf
    import src.desk as desk

    p = tmp_path / "demo.json"
    monkeypatch.setattr(pf, "paper_file", lambda mode: p)
    monkeypatch.setattr(desk, "paper_file", lambda mode: p)
    test = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45
    ).run()

    def ok():
        assert not test.exception, [x.message for x in test.exception]
        assert not test.error, [x.value for x in test.error]

    def click(label):
        next(x for x in test.button if x.label == label).click().run()
        ok()

    def change(label, value):
        next(x for x in test.segmented_control if x.label == label).set_value(
            value
        ).run()
        ok()

    ok()
    test.switch_page("views/terminal.py").run()
    ok()
    assert not p.exists()
    assert not next(x for x in test.button if x.label == "Acheter GLD").disabled
    assert next(x for x in test.button if x.label == "Vendre GLD").disabled
    click("Acheter GLD")
    assert read_json(p)["state"]["qty"] > 0
    change("Mode", "Expert")
    assert not next(x for x in test.button if x.label == "Vendre GLD").disabled
    click("Vendre GLD")
    assert read_json(p)["state"]["qty"] == 0
    click("Refuser le signal")
    click("Accepter le signal")
    test.switch_page("views/paper.py").run()
    ok()
    click("Rejouer la séance")
    assert len(read_json(p)["journal"]) == 5


def test_connected_ui(tmp_path, monkeypatch):
    """Faire avancer une horloge contrôlée autour du week-end de Thanksgiving."""
    import src.desk as desk
    from streamlit.testing.v1 import AppTest

    # Cette application isolée ne crée pas le routeur multipage.
    monkeypatch.setattr(desk.st, "page_link", lambda *args, **kwargs: None)
    path = tmp_path / "live.json"
    monkeypatch.setattr(desk, "paper_file", lambda mode: path)
    monkeypatch.setattr(desk, "finalized", lambda: pd.Timestamp("2026-11-25"))
    original = o.utc
    clock = [pd.Timestamp("2026-11-25T21:35Z")]
    monkeypatch.setattr(
        o, "utc", lambda value=None: original(clock[0] if value is None else value)
    )
    app = AppTest.from_string(
        """
from src.desk import render
from src.ui import ss
import pandas as pd
days=pd.to_datetime(["2026-11-24","2026-11-25","2026-11-27","2026-11-30"])
n=ss.get("n",2)
ss.prices=pd.DataFrame(dict(Open=[101.,103.,109.,110.],Close=[102.,102.,109.,120.]),index=days).iloc[:n]
ss.risk=pd.DataFrame(dict(decision=days[:-1],real=[0.0]*(n-1)+[None]*(4-n),mu=0.25,sigma=1.,VaR=1.5,ES=2.),index=days[1:]).iloc[:n]
ss.source="Connecté"
ss.mode="Investisseur"
ss.profile="Modéré"
ss.level=95
ss.model="GRU"
ss.cfg={"test":"2025-01-01"}
ss.ranking=pd.DataFrame([dict(Risque="GARCH",p=1,q=1,Distribution="Student",Admis=True)])
render(True)
""",
        default_timeout=25,
    ).run()

    def click(label):
        assert not app.exception and not app.error
        next(x for x in app.button if x.label == label).click().run()
        assert not app.exception and not app.error

    click("Créer le portefeuille simulé")
    click("Acheter GLD")
    assert read_json(path)["pending"]["order"]["action"] == "buy"
    assert read_json(path)["state"]["qty"] == 0
    clock[0] = pd.Timestamp("2026-11-27T14:29Z")
    app.run()
    assert not app.exception
    assert not any(
        not b.disabled
        and b.label
        in (
            "Acheter GLD",
            "Comptabiliser la séance",
            "Annuler l’ordre et conserver les parts",
        )
        for b in app.button
    )
    clock[0] = pd.Timestamp("2026-11-27T18:20Z")
    app.session_state["n"] = 3
    app.run()
    click("Comptabiliser la séance")
    assert read_json(path)["state"]["qty"] > 0
    assert read_json(path)["pending"]["day"] == "2026-11-30"


def test_strategy_before_after(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import src.trading.portfolio as pf
    import src.desk as desk

    path = tmp_path / "demo.json"
    monkeypatch.setattr(pf, "paper_file", lambda mode: path)
    monkeypatch.setattr(desk, "paper_file", lambda mode: path)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45
    ).run()
    next(x for x in app.segmented_control if x.label == "Mode").set_value(
        "Expert"
    ).run()
    app.switch_page("views/strategy.py").run()
    assert not app.exception, [x.message for x in app.exception]

    def submit():
        next(x for x in app.button if x.label == "Appliquer les règles").click().run()
        assert not app.exception, [x.message for x in app.exception]
        assert any("Simulation recalculée" in x.value for x in app.success)
        assert not path.exists()

    next(x for x in app.radio if x.label == "Dimensionnement").set_value("Fixe")
    next(x for x in app.number_input if x.label == "Poids fixe (%)").set_value(30.0)
    submit()
    assert app.session_state["method"] == "Fixe"
    assert app.session_state["expert_rule"]["fixed"] == 30
    assert any("30 000,00" in x.value for x in app.markdown)
    next(x for x in app.number_input if x.label == "Entrée au-dessus de (%)").set_value(
        10.0
    )
    submit()
    assert any("Aucun ordre" in x.value for x in app.info)
    assert any(
        "100 000,00" in x.value and "Capital final" in x.value for x in app.markdown
    )
    app.switch_page("views/terminal.py").run()
    assert not app.exception
    assert any("Cible 0,00" in x.value for x in app.markdown)
    assert not path.exists()
