import streamlit as st

from src.risk.engine import scores
from src.trading.portfolio import target
from src.ui import (
    expert,
    fmt,
    graph,
    heading,
    method,
    money,
    notices,
    pct,
    period,
    rule,
    selected,
    signal_card,
    ss,
    stats,
)

heading(
    "Vue d’ensemble",
    selected()
    + "  ·  "
    + ("Configuration manuelle" if expert() else "Sélection sur la validation")
    + "  ·  Horizon de 1 séance",
)
st.page_link("views/terminal.py",label="Acheter / Vendre GLD · Trading Terminal",icon=":material/swap_horiz:")
price = ss.prices.Close
move = 100 * (price.iloc[-1] / price.iloc[-2] - 1)
row = ss.risk.iloc[-1]
weight, why = target(row, rule(), method())
stats(
    [
        ("Clôture GLD", money(price.iloc[-1]), f"{move:+.2f} % sur la séance"),
        ("Rendement prévu", pct(row.mu), "Prochaine clôture", "pos" if row.mu >= 0 else "neg"),
        (f"VaR à {ss.level} %", pct(row.VaR), "Seuil de perte sur GLD"),
        (f"ES à {ss.level} %", pct(row.ES), "Perte moyenne au-delà du seuil"),
    ]
)
left, right = st.columns([1.9, 1], gap="medium")
with left:
    with st.container(border=True, key="overview"):
        st.subheader("Cours de GLD")
        choice = st.segmented_control(
            "Historique",
            ["1 mois", "3 mois", "1 an", "Tout"],
            default="1 an",
            label_visibility="collapsed",
        )
        n = {"1 mois": 21, "3 mois": 63, "1 an": 252}.get(choice, len(price))
        graph({"Clôture ajustée": price.tail(n)}, height=292, unit=" $", fill=True)
with right:
    signal_card(row, row.name, weight, why)
st.caption(
    "Projection pour un portefeuille initial de 100 000 USD. Retrouvez vos parts et votre solde dans Trading Terminal."
)
notices()
a, b = st.columns([1.9, 1], gap="medium")
with a, st.container(border=True, key="decision_info"):
    st.subheader("Pourquoi cette configuration ?")
    val = ss.ranking.iloc[0]
    st.write(
        f"Le classement des configurations ({len(ss.ranking)}) privilégie celles qui passent les tests de couverture de la VaR. Le score VaR–ES le plus bas l’emporte. QLIKE départage les égalités."
    )
    st.caption(
        f"Validation · MAE de {fmt(val.MAE, 3)} point · {int(val.Dépassements)} dépassements sur {len(period('Validation'))} séances"
    )
    st.page_link("views/models.py", label="Explorer les modèles", icon=":material/arrow_forward:")
with b, st.container(border=True, key="observed_risk"):
    st.subheader("Risque observé en test")
    test = period("Test")
    if len(test):
        score = scores(test, ss.level)
        st.metric("Dépassements de VaR", pct(score["Taux (%)"]))
        st.caption(f"{score['Dépassements']} sur {len(test)} séances · {100 - ss.level} % attendus")
    st.page_link("views/risk.py", label="Examiner le risque", icon=":material/arrow_forward:")
