import pandas as pd
import streamlit as st

from src.common import read_json
from src.data.market import next_session
from src.trading.portfolio import initial, metrics, simulate, paper_file
from src.ui import graph, money, period, stats

from src.trading.portfolio import DYNAMIC, FIXED, target
from src.ui import expert, heading, method, pct, rule, selected, signal_card, ss


@st.cache_data(show_spinner=False, max_entries=16)
def validation(prices, rows, cfg, size):
    hist = simulate(prices, rows, cfg, size)
    return metrics(hist), hist.Capital


def preview():
    # Reprendre la date du portefeuille de démo, même au milieu d'une relecture.
    demo = ss.source == "Démo"
    book = read_json(paper_file("demo" if demo else "live"), {})
    state = book.get("state", initial())
    series = ss.risk
    if demo:
        if book:
            log = book["journal"]
            day = next_session(log[-1]["Date"]) if log else pd.Timestamp(book["start"])
            if day not in ss.prices.index or day not in series.index:
                return None, state
        else:
            sample = period("Test")
            if sample.empty:
                return None, state
            day = sample.index[-min(len(sample), ss.get("demo_count", 5))]
        return series.loc[day], state
    return series.iloc[-1], state


def settings_label(cfg, size):
    risk = {"VaR": "VaR", "ES": "ES", "sigma": "Volatilité"}[cfg["measure"]]
    sizing = (
        "poids " + pct(cfg["fixed"])
        if size == FIXED
        else risk + " · budget " + pct(cfg["budget"])
    )
    return f"{size} · {sizing} · plafond {pct(cfg['cap'])} · seuil {cfg['threshold']:.3f} %"


heading(
    "Stratégie",
    selected()
    + " · Décision après clôture et exécution simulée à l’ouverture suivante.",
)
previous = rule(), method()
applied = False
banner = st.container()
a, b = st.columns([1.13, 1], gap="medium")
with a:
    with st.container(border=True):
        if expert():
            st.subheader("Configurer les règles")
            cfg = rule()
            with st.form("strategy"):
                choice = st.radio(
                    "Dimensionnement",
                    [FIXED, DYNAMIC],
                    index=int(method() == DYNAMIC),
                    horizontal=True,
                )
                st.caption(
                    "Fixe utilise le poids fixe. Dynamique utilise le budget et la mesure de risque. Les autres règles s’appliquent aux deux."
                )
                col1, col2 = st.columns(2)
                cfg["threshold"] = col1.number_input(
                    "Entrée au-dessus de (%)",
                    -5.0,
                    10.0,
                    cfg["threshold"],
                    step=0.05,
                    format="%.3f",
                )
                cfg["cap"] = col2.number_input(
                    "Exposition maximale (%)", 0.0, 100.0, cfg["cap"]
                )
                cfg["fixed"] = col1.number_input(
                    "Poids fixe (%)", 0.0, 100.0, cfg["fixed"]
                )
                cfg["budget"] = col2.number_input(
                    "Budget de risque (%)", 0.01, 20.0, cfg["budget"], step=0.1
                )
                measures = ["VaR", "ES", "sigma"]
                cfg["measure"] = st.selectbox(
                    "Mesure dynamique",
                    measures,
                    index=measures.index(cfg["measure"]),
                    format_func=lambda v: "Volatilité" if v == "sigma" else v,
                )
                cfg["fee"] = col1.number_input(
                    "Frais (%)", 0.0, 5.0, cfg["fee"], step=0.01
                )
                cfg["slip"] = col2.number_input(
                    "Glissement (%)", 0.0, 5.0, cfg["slip"], step=0.01
                )
                cfg["stop"] = col1.number_input(
                    "Stop-loss (%)",
                    0.0,
                    100.0,
                    cfg["stop"],
                    help="Zéro désactive la règle.",
                )
                cfg["take"] = col2.number_input(
                    "Take-profit (%)",
                    0.0,
                    500.0,
                    cfg["take"],
                    help="Zéro désactive la règle.",
                )
                if st.form_submit_button("Appliquer les règles", type="primary"):
                    ss.expert_rule = cfg.copy()
                    ss.method = choice
                    applied = True
                    ss.strategy_before = previous
                    st.success("Règles appliquées · " + settings_label(cfg, choice))
                    if choice == DYNAMIC and cfg["fixed"] != previous[0]["fixed"]:
                        st.info(
                            "Le poids fixe est enregistré. Sélectionne Fixe pour l’utiliser."
                        )
                    if choice == FIXED and any(
                        cfg[k] != previous[0][k] for k in ("measure", "budget")
                    ):
                        st.info(
                            "Budget et mesure de risque enregistrés. Sélectionne Dynamique pour les utiliser."
                        )
        else:
            st.subheader("Règle proposée · " + ss.profile)
            st.write(
                f"Budget de risque journalier de **{pct(rule()['budget'])}** du portefeuille. La stratégie vise une position quand le rendement prévu est strictement positif. Elle reste en liquidités si le contrôle de couverture en validation échoue."
            )
            st.write(
                "Le poids dynamique correspond au budget divisé par le risque estimé de GLD, dans la limite de 100 % du portefeuille."
            )
            st.caption(
                "Modifie ton profil dans le menu de gauche. En mode Expert, tu peux aussi régler les seuils, les coûts et les plafonds."
            )
        st.page_link(
            "views/backtest.py",
            label="Comparer les stratégies",
            icon=":material/arrow_forward:",
        )
with b:
    active, size = rule(), method()
    row, state = preview()
    if row is not None:
        close = float(ss.prices.at[row.decision, "Close"])
        w, reason = target(row, active, size, state, close)
        signal_card(row, row.name, w, reason, state["value"])
        st.caption(
            f"Projection sur {money(state['value'])} · {state['qty']} parts détenues · dernier cours connu {money(close)}."
        )
        if reason.startswith("Prévision"):
            st.info(
                f"Prévision {row.mu:.4f} % ≤ seuil {active['threshold']:.3f} %. La cible reste à zéro."
            )
        elif w > 0 and w >= active["cap"] / 100:
            st.info(
                "L’exposition maximale limite la position. Augmenter le poids ou le budget ne changera pas cette cible."
            )
        if applied:
            old_w, _ = target(row, previous[0], previous[1], state, close)
            st.write(
                f"**Cible avant → après** · {money(old_w * state['value'])} → {money(w * state['value'])}"
            )
    else:
        st.info(
            "Aucune prochaine séance disponible pour cette démo. Le bilan de validation reste accessible."
        )
    st.page_link(
        "views/terminal.py",
        label="Acheter / Vendre GLD · Trading Terminal",
        icon=":material/swap_horiz:",
    )
    st.caption(
        "Appliquer recalcule la stratégie sans passer d’ordre. Pour la suivre, choisis « Accepter le signal » dans le terminal. Un ordre connecté déjà enregistré reste inchangé."
    )
    if ss.source == "Connecté":
        st.caption(
            "Projection de la prochaine clôture disponible. Vérifie la séance et l’heure limite dans le terminal."
        )

rows = period("Validation")
if not rows.empty:
    score, curve = validation(ss.prices, rows, active, size)
    before = ss.get("strategy_before") if expert() else None
    baseline, oldcurve = (
        validation(ss.prices, rows, *before) if before else (None, None)
    )

    def detail(k, formatter):
        return (
            "Avant · " + formatter(baseline[k])
            if baseline is not None
            else "Validation"
        )

    with banner:
        if applied:
            st.success("Simulation recalculée · " + settings_label(active, size))
        st.subheader("Résultats sur la validation")
        st.caption(
            f"{rows.index[0]:%d/%m/%Y} – {rows.index[-1]:%d/%m/%Y} · {len(rows)} séances · Capital initial 100 000 USD · {size}"
        )
        stats(
            [
                (
                    "Capital final",
                    money(score["Capital ($)"]),
                    detail("Capital ($)", money),
                ),
                ("Rendement net", pct(score["Net (%)"]), detail("Net (%)", pct)),
                (
                    "Baisse maximale",
                    pct(score["Repli max (%)"]),
                    detail("Repli max (%)", pct),
                ),
                (
                    "Ordres et coûts",
                    f"{score['Ordres']} · {money(score['Coûts ($)'])}",
                    f"Avant · {baseline['Ordres']} · {money(baseline['Coûts ($)'])}"
                    if baseline is not None
                    else "Frais et glissement",
                ),
            ]
        )
        if score["Ordres"] == 0:
            st.info(
                "Aucun ordre sur cette période. Vérifie le seuil d’entrée, l’exposition maximale et le poids de la stratégie."
            )
        if applied and oldcurve.equals(curve):
            st.info(
                "Capital identique avec ces deux réglages sur la validation. Les paramètres ont bien été enregistrés."
            )
    with st.container(border=True):
        st.subheader("Évolution du capital simulé")
        lines = {"Réglages actifs": curve}
        if before:
            lines["Avant la modification"] = oldcurve
            st.caption("Avant · " + settings_label(*before))
        st.caption("Actif · " + settings_label(active, size))
        graph(lines, height=255, unit=" $")
else:
    with banner:
        st.info("La période de validation est vide. Vérifie les dates du Laboratoire.")

st.caption(
    "La simulation historique repart de 100 000 USD. Le terminal conserve son propre solde. Les seuils de sortie sont contrôlés à la clôture, avec exécution à l’ouverture suivante."
)
