import pandas as pd
import streamlit as st

from src.common import REPORTS, ROOT, atomic, save_json
from src.trading.portfolio import CASH, DYNAMIC, FIXED, HOLD, metrics, simulate
from src.ui import (
    download,
    graph,
    heading,
    method,
    money,
    pct,
    period,
    rule,
    selected,
    ss,
    stats,
    table,
)

heading(
    "Backtest", "100 000 USD par stratégie · Parts entières · Exposition de 0 à 100 % · Sans levier"
)
a, b = st.columns([2, 1])
split = a.radio("Période", ["Validation", "Test"], horizontal=True)
double = b.toggle("Doubler les coûts", value=False)
data = period(split)
if data.empty:
    st.info("Aucune séance dans cette période.")
    st.stop()
if split == "Test":
    st.caption(
        "Test exploratoire · La période de référence a déjà été consultée dans les études précédentes."
    )
if len(data) > 1:
    start, end = st.select_slider(
        "Plage de simulation",
        options=list(data.index),
        value=(data.index[0], data.index[-1]),
        key="period_" + split + str(len(data)),
        format_func=lambda x: x.strftime("%d/%m/%Y"),
    )
    data = data.loc[start:end]
cfg = rule()
if double:
    cfg["fee"] *= 2
    cfg["slip"] *= 2


@st.cache_data(show_spinner=False, max_entries=20)
def run(prices, forecast, rules):
    return {
        label: simulate(prices, forecast, rules, label) for label in [DYNAMIC, FIXED, HOLD, CASH]
    }


journals = run(ss.prices, data, cfg)
summary = pd.DataFrame({label: metrics(frame) for label, frame in journals.items()}).T
s = summary.loc[method()]
stats(
    [
        ("Capital final", money(s["Capital ($)"]), method()),
        (
            "Rentabilité nette",
            pct(s["Net (%)"]),
            "Après frais et glissement",
            "pos" if s["Net (%)"] >= 0 else "neg",
        ),
        ("Drawdown maximal", pct(s["Repli max (%)"]), "Depuis le dernier sommet"),
        ("Coûts", money(s["Coûts ($)"]), str(int(s["Ordres"])) + " ordres"),
    ]
)
with st.container(border=True):
    chart = (
        st.segmented_control(
            "Mesure",
            ["Capital", "Drawdown", "Exposition"],
            default="Capital",
            label_visibility="collapsed",
        )
        or "Capital"
    )
    graph(
        {label: j[chart] for label, j in journals.items()},
        height=350,
        unit=" $" if chart == "Capital" else " %",
    )
    delta = summary.loc[DYNAMIC, "Repli max (%)"] - summary.loc[FIXED, "Repli max (%)"]
    net = summary.loc[DYNAMIC, "Net (%)"] - summary.loc[FIXED, "Net (%)"]
    st.write(
        f"**Dynamique comparée à fixe** · Écart de drawdown signé {delta:+.2f} points · Écart de rendement net {net:+.2f} points."
    )
    st.caption(
        "Un écart positif de drawdown indique une baisse maximale moins forte. Vérifie aussi la différence d’exposition moyenne."
    )
st.subheader("Performance comparée")
table(summary.round(3))
st.caption(
    "Position valorisée à la dernière clôture, sans liquidation forcée. Sharpe calculé avec un taux sans risque nul sur une base de 252 séances. Les liquidités ne sont pas rémunérées."
)
download("Télécharger la comparaison", summary, "comparaison.csv")
st.subheader("Journal des opérations")
which = st.selectbox("Portefeuille", list(journals), index=list(journals).index(method()))
detail = journals[which]
only = st.checkbox("Afficher uniquement les achats et ventes")
table(
    (detail[detail.Quantité != 0] if only else detail).sort_index(ascending=False).round(4),
    height=325,
)
download("Journal complet", detail, "ordres.csv")
if st.button("Enregistrer le scénario et les quatre journaux", icon=":material/save:"):
    path = REPORTS / "backtests" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    save_json(
        path / "configuration.json",
        dict(
            model=selected(),
            level=ss.level,
            config=ss.cfg,
            rules=cfg,
            source=ss.source,
            start=data.index[0],
            end=data.index[-1],
            data_id=ss.busy_id,
        ),
    )
    atomic(path / "comparaison.csv", summary.to_csv())
    for label, j in journals.items():
        atomic(path / (label + ".csv"), j.to_csv())
    st.success(str(path.relative_to(ROOT)))
