import json

import numpy as np
import pandas as pd
import streamlit as st

from src.common import read_json
from src.experiments import exp_folder, read_frame
from src.models.engine import FEATURES, MODELS
from src.risk.engine import scores
from src.ui import (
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
    "Laboratoire de modèles",
    "Prévoir le rendement logarithmique de la prochaine séance à partir des clôtures validées.",
)
if expert():
    cfg = ss.cfg.copy()
    with st.expander("Configurer et entraîner les modèles", expanded=True):
        with st.form("models"):
            names = st.multiselect("Modèles à comparer", MODELS, default=ss.names)
            cfg["features"] = st.multiselect(
                "Variables disponibles à la clôture", FEATURES, default=cfg["features"]
            )
            st.caption(
                "ARIMA, SARIMA et les références simples utilisent la série de rendement seule. SARIMAX inclut les variables choisies."
            )
            use_opt = st.checkbox(
                "Optimisation Optuna sur la période de réglage", value=cfg["trials"] > 1
            )
            monthly = st.checkbox(
                "Walk-forward mensuel · réentraîner sur un historique croissant",
                value=cfg.get("monthly", False),
                help="Rejoue chaque mois avec les données antérieures. Ce calcul peut prendre plusieurs minutes par modèle.",
            )
            if monthly:
                cfg["monthly"] = True
            else:
                cfg.pop("monthly", None)
            with st.expander("Périodes et paramètres avancés"):
                st.caption(
                    "Chaque date commence une nouvelle période. Après le test, les graphiques sont exploratoires."
                )
                dates = ["start", "tune", "calibration", "validation", "test"]
                cols = st.columns(3)
                for i, (field, label) in enumerate(
                    zip(
                        dates,
                        [
                            "Apprentissage",
                            "Réglage ML",
                            "Calibration du risque",
                            "Validation",
                            "Test",
                        ],
                    )
                ):
                    cfg[field] = str(
                        cols[i % 3].date_input(
                            label, pd.Timestamp(cfg[field]).date(), format="DD/MM/YYYY"
                        )
                    )
                st.markdown("**Variables et réseaux**")
                options = [
                    ("lag", "Retard (séances)", 1, 20),
                    ("vol", "Volatilité (séances)", 2, 90),
                    ("volume", "Volume de référence", 2, 100),
                    ("momentum", "Momentum", 1, 90),
                    ("average", "Moyenne mobile", 2, 120),
                    ("rsi", "Période RSI", 2, 90),
                    ("window", "Fenêtre récurrente", 1, 60),
                    ("units", "Unités", 2, 128),
                    ("layers", "Couches", 1, 4),
                    ("batch", "Taille du lot", 4, 256),
                    ("epochs", "Époques", 1, 200),
                    ("patience", "Patience", 1, 50),
                    ("trees", "Arbres", 10, 500),
                    ("depth", "Profondeur", 1, 15),
                    ("season", "Saison SARIMA", 2, 30),
                ]
                cols = st.columns(3)
                for i, (field, label, low, high) in enumerate(options):
                    cfg[field] = cols[i % 3].number_input(label, low, high, cfg[field])
                cfg["lr"] = cols[0].number_input(
                    "Taux Adam", 0.00001, 0.1, cfg["lr"], format="%.5f", step=0.0001
                )
                cfg["dropout"] = cols[1].number_input(
                    "Dropout", 0.0, 0.8, cfg["dropout"], step=0.05
                )
                cfg["alpha"] = cols[2].number_input(
                    "Alpha Ridge et MLP", 0.0001, 1000.0, cfg["alpha"], format="%.4f"
                )
                cfg["order"] = [
                    col.number_input("ARIMA · " + label, 0, limit, v)
                    for col, label, limit, v in zip(st.columns(3), "pdq", [5, 2, 5], cfg["order"])
                ]
                trials = st.slider("Essais si Optuna est activé", 2, 30, max(5, cfg["trials"]))
            apply = st.form_submit_button(
                "Entraîner ou charger la sélection", type="primary", icon=":material/play_arrow:"
            )
        if apply:
            cfg["trials"] = trials if use_opt else 1
            try:
                if not names or not cfg["features"]:
                    raise ValueError("Choisir au moins un modèle et une variable.")
                if not all(cfg[a] < cfg[b] for a, b in zip(dates, dates[1:])) or cfg["test"] >= str(
                    ss.prices.index[-1].date()
                ):
                    raise ValueError(
                        "Vérifier l’ordre des cinq dates et réserver des séances de test."
                    )
                bar = st.progress(0.0)
                set_result(cfg, names, ss.risks, ss.level, lambda x, n: bar.progress(x, text=n))
                ss.saved_expert = (cfg, names, ss.risks, ss.level)
                bar.empty()
                st.success("Comparaison chargée · " + selected())
            except Exception as exc:
                st.error(str(exc)[:900])
else:
    st.info(
        "Le mode Investisseur compare les modèles disponibles et leurs scénarios de risque. Passe en mode Expert pour changer les variables ou lancer Optuna."
    )
notices()
st.subheader(selected())
split = st.radio("Échantillon", ["Validation", "Test"], horizontal=True)
sample = period(split)
s = scores(sample, ss.level)
stats(
    [
        ("MAE", fmt(s["MAE"], 4), "Point de rendement"),
        ("RMSE", fmt(s["RMSE"], 4), "Point de rendement"),
        ("Séances", len(sample), split),
        ("Prochaine prévision", pct(ss.risk.mu.iloc[-1]), str(ss.risk.index[-1].date())),
    ]
)
with st.container(border=True):
    st.subheader("Rendement réel et prévision à un jour")
    count = (
        st.slider("Séances affichées", 10, len(sample), min(60, len(sample)))
        if len(sample) > 10
        else len(sample)
    )
    show = sample.tail(count)
    graph({"Observé": show.real, "Prévu": show.mu}, unit=" %", colors=["#879892", GREEN])
    download("Prévisions avec dates", sample, "previsions.csv")
st.subheader("Comparaison des modèles de rendement")
folder = exp_folder(ss.prices, ss.cfg)
rows = []
for name in ss.ranking.Modèle.unique():
    data = read_frame(folder / name / "returns.csv").reindex(sample.index)
    err = data.real - data.mu
    values = read_json(folder / name / "info.json")
    rows.append(
        {
            "Modèle": name,
            "MAE": err.abs().mean(),
            "RMSE": np.sqrt((err**2).mean()),
            "MAE réglage": values["metrics"]["MAE"],
            "Entraînement (s)": values["metrics"]["secondes"],
        }
    )
table(pd.DataFrame(rows).sort_values("MAE").round(5), hide_index=True)
st.caption(
    "La sélection sur le risque utilise le score conjoint VaR–ES en validation. Le modèle retenu peut donc avoir une MAE supérieure à un autre modèle."
)
with st.expander("Paramètres, historique et essais"):
    st.json(ss.info["params"])
    if ss.info["history"]:
        hist = pd.DataFrame(ss.info["history"], columns=["Apprentissage", "Réglage"])
        hist.index += 1
        graph({k: hist[k] for k in hist}, height=230)
    if ss.info["trials"]:
        table(pd.DataFrame(ss.info["trials"]))
    st.download_button(
        "Exporter la configuration",
        json.dumps(ss.info, ensure_ascii=False, indent=2),
        "modele.json",
    )
