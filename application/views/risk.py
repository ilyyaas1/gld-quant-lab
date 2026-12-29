import pandas as pd
import streamlit as st

from src.risk.engine import FAMILIES, LAWS, scores
from src.ui import (
    GOLD,
    GREEN,
    download,
    expert,
    fmt,
    graph,
    heading,
    notices,
    pct,
    period,
    selected,
    set_result,
    ss,
    stats,
    table,
)

heading(
    "Gestion du risque",
    "Les calculs portent sur GLD à un jour. Les pertes sont exprimées en points de rendement logarithmique.",
)
if expert():
    with st.form("risk_form"):
        a, b, c = st.columns(3)
        automatic = len(ss.risks) > 1
        family = a.selectbox(
            "Volatilité",
            ["Comparer les six configurations"] + FAMILIES,
            index=0 if automatic else 1 + FAMILIES.index(ss.risks[0][0]),
        )
        law = b.selectbox("Distribution si modèle unique", LAWS, index=LAWS.index(ss.risks[0][1]))
        level = c.selectbox(
            "Confiance (%)", [90, 95, 97.5, 99], index=[90, 95, 97.5, 99].index(ss.level)
        )
        a, b = st.columns(2)
        p = a.number_input("Ordre p", 1, 4, ss.risks[0][2])
        q = b.number_input("Ordre q", 1, 4, ss.risks[0][3])
        if st.form_submit_button("Recalculer et appliquer", type="primary"):
            risks = (
                [(f, l, p, q) for f in FAMILIES for l in LAWS]
                if family not in FAMILIES
                else [(family, law, p, q)]
            )
            try:
                with st.spinner("Calcul des variances et des pertes…"):
                    set_result(ss.cfg, ss.names, risks, level)
                    ss.saved_expert = (ss.cfg, ss.names, risks, level)
            except Exception as exc:
                st.error(str(exc)[:800])
st.subheader(selected())
notices()
r = ss.risk.iloc[-1]
stats(
    [
        ("Volatilité", pct(r.sigma), "Écart-type journalier"),
        (f"VaR {ss.level} %", pct(r.VaR), "Seuil estimé"),
        (f"ES {ss.level} %", pct(r.ES), "Perte moyenne au-delà"),
        ("ARCH-LM", fmt(ss.info["diagnostics"]["p ARCH"], 4), "p-valeur · 12 retards"),
    ]
)
which = st.radio("Période", ["Validation", "Test"], horizontal=True)
data = period(which)
m = scores(data, ss.level)
with st.container(border=True):
    st.subheader("Pertes observées et risque prévu")
    graph(
        {"Perte": data.loss, "VaR": data.VaR, "ES": data.ES},
        unit=" %",
        colors=["#9aa9a8", GOLD, GREEN],
        markers=data.loc[data.breach, "loss"],
    )
    st.write(
        f"**{m['Dépassements']} dépassements sur {len(data)} séances** · {pct(m['Taux (%)'])} observés pour {pct(100 - ss.level)} attendus."
    )
    if m["Kupiec"] < 0.05 or m["Christoffersen"] < 0.05:
        st.warning("Au moins un test de couverture rejette la calibration au seuil de 5 %.")
    if data.breach.any():
        ext = data[data.breach]
        st.caption(
            f"Les jours de dépassement · perte moyenne {pct(ext.loss.mean())} · ES moyenne prévue {pct(ext.ES.mean())}."
        )
    download("Télécharger les mesures", data, "risque.csv")
with st.expander("Tests et paramètres"):
    table(pd.DataFrame([m]).round(5), hide_index=True)
    st.json({"Calibration": ss.info["diagnostics"], "Coefficients": ss.params})
    st.caption(
        "Kupiec contrôle la fréquence des dépassements. Christoffersen examine également leur dépendance. Le classement favorise les plus petits scores VaR–ES puis QLIKE."
    )
st.subheader("Classement en validation")
table(ss.ranking.round(5), hide_index=True, height=305)
download("Exporter la comparaison", ss.ranking, "classement_risque.csv")
