import json

import pandas as pd
import streamlit as st

from src.common import REPORTS, ROOT, read_json
from src.data.market import audit, finalized, ingest, quote, refresh
from src.ui import GOLD, download, fmt, graph, heading, money, ss, stats, table

heading("Données de marché", "GLD · Séances de New York · Prix ajustés en USD par part")
data = ss.prices
clean, bad, info = audit(data.reset_index(), data.index[0], data.index[-1])
stats(
    [
        ("Séances", fmt(len(data), 0), "Historique disponible"),
        ("Dernière clôture", money(data.Close.iloc[-1]), str(data.index[-1].date())),
        ("Séances absentes", len(info["manquantes"]), "Calendrier NYSE"),
        ("Lignes rejetées", len(bad), "Historique actif"),
    ]
)
if ss.requested == "Connecté":
    auto = st.toggle(
        "Actualiser le cours indicatif chaque minute et vérifier la clôture", value=False
    )

    @st.fragment(run_every=60 if auto else None)
    def tick():
        try:
            price, stamp = quote()
            st.info(
                f"Dernier cours indicatif GLD · {money(price)} · {stamp}. Publication potentiellement différée par Yahoo Finance."
            )
            if auto and (ss.source == "Démo" or data.index[-1] < finalized()):
                latest = refresh()
                if latest["publie"]:
                    ss.message = ""
                    st.rerun(scope="app")
                else:
                    st.warning("Publication suspendue. Voir le rapport de contrôle.")
        except Exception as exc:
            st.warning("Actualisation indisponible · " + str(exc)[:220])

    tick()
    st.caption(
        "La cotation minute sert à l’affichage. La clôture devient admissible 20 minutes après la fin de séance, une fois reçue et contrôlée."
    )
with st.container(border=True):
    a, b = st.columns([2, 1])
    a.subheader("Historique prix et volumes")
    n = b.selectbox(
        "Période",
        [60, 252, 504, len(data)],
        index=1,
        format_func=lambda x: f"{x} séances",
        label_visibility="collapsed",
    )
    graph({"Clôture": data.Close.tail(n)}, height=240, fill=True, unit=" $")
    vol = data.Volume.tail(n) / 1e6
    st.caption("Volume échangé en millions de parts")
    st.bar_chart(vol, color=GOLD, height=145)
with st.expander("Audit et provenance", expanded=True):
    st.write(
        f"Du {data.index[0]:%d/%m/%Y} au {data.index[-1]:%d/%m/%Y} · {info['volume_nul']} volume(s) nul(s)."
    )
    st.caption(
        "Démo · Yahoo Finance via yfinance, ajustement automatique. Le calendrier tient compte des fermetures anticipées. Les relevés corrigés gardent leur copie brute."
    )
    audit_report = read_json(REPORTS / "audit/dernier.json")
    if audit_report:
        st.write("Dernier import ou téléchargement")
        st.json(audit_report, expanded=False)
        file = ROOT / "data/quarantine" / (audit_report["acq_utc"] + ".csv")
        if file.exists() and audit_report["rejets"]:
            table(pd.read_csv(file).head(100))
            st.download_button("Exporter les anomalies", file.read_bytes(), "anomalies.csv")
    st.download_button(
        "Exporter l’audit actif", json.dumps(info, ensure_ascii=False, indent=2), "audit.json"
    )
with st.expander("Importer mon historique GLD ajusté"):
    st.write(
        "Colonnes requises · Date, Open, High, Low, Close, Volume. Fournir un historique complet depuis 2018. Un import valide remplace la copie de travail du mode connecté."
    )
    file = st.file_uploader("Fichier CSV", type="csv")
    if file and st.button("Auditer et importer"):
        try:
            frame = pd.read_csv(file)
            last = pd.to_datetime(frame.Date.astype(str).str[:10], errors="coerce").max()
            if last > finalized() or last < pd.Timestamp("2025-02-01"):
                raise ValueError("Vérifier la période et la dernière clôture disponible.")
            result = ingest(frame, "Import CSV local", last, "2018-01-01")
            if result["publie"]:
                ss.tried = True
                ss.message = ""
                st.success(
                    "Historique validé. Sélectionner Connecté dans le menu ou recharger la page."
                )
            else:
                st.warning("Import bloqué. Corriger les anomalies ou les séances manquantes.")
            st.json(result, expanded=False)
        except Exception as exc:
            st.error(str(exc))
with st.expander("Consulter les lignes OHLCV"):
    table(data.sort_index(ascending=False))
    download("Exporter les données", data, "GLD_daily.csv")
