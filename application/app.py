import streamlit as st

from src.common import CONFIG, DEMO, LIVE, ROOT
from src.data.market import finalized, read_prices, refresh
from src.experiments import fingerprint
from src.models.engine import ADVANCED, DEFAULT
from src.trading.portfolio import BASE_RULE, DYNAMIC
from src.ui import RISK_OPTIONS, expert, set_result, ss

st.set_page_config(
    page_title="GLD Quant Lab", page_icon=":material/stacked_line_chart:", layout="wide"
)

st.markdown(
    "<style>" + (ROOT / "src/style.css").read_text(encoding="utf8") + "</style>",
    unsafe_allow_html=True,
)
pages = [
    st.Page("views/" + file + ".py", title=label, icon=":material/" + icon + ":", default=i == 0)
    for i, (file, label, icon) in enumerate(
        [
            ("home", "Vue d’ensemble", "space_dashboard"),
            ("market", "Données de marché", "candlestick_chart"),
            ("models", "Laboratoire", "neurology"),
            ("risk", "Gestion du risque", "shield"),
            ("strategy", "Stratégie", "tune"),
            ("backtest", "Backtest", "monitoring"),
            ("terminal", "Trading Terminal", "swap_horiz"),
            ("paper", "Paper trading", "account_balance_wallet"),
        ]
    )
]
page = st.navigation(pages, position="hidden")
ss.setdefault("expert_rule", BASE_RULE.copy())
ss.setdefault("method", DYNAMIC)
ss.setdefault("profile", "Modéré")
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brandmark"><i></i><i></i><i></i></div>GLD Quant Lab</div>',
        unsafe_allow_html=True,
    )
    ss.mode = (
        st.segmented_control(
            "Mode",
            ["Investisseur", "Expert"],
            default="Investisseur",
            width="stretch",
            selection_mode="single",
            label_visibility="collapsed",
            key="mode_choice",
        )
        or "Investisseur"
    )
    if not expert():
        ss.profile = st.selectbox(
            "Profil de risque", list(CONFIG["profiles"]), index=1, key="profile_widget"
        )
    st.markdown('<div class="side-label">Analyse</div>', unsafe_allow_html=True)
    for i, item in enumerate(pages):
        if i == 4:
            st.markdown('<div class="side-label">Simulation</div>', unsafe_allow_html=True)
        st.page_link(item, width="stretch")
    st.divider()
    src = st.radio("Données", ["Démo", "Connecté"], horizontal=True, key="requested")
    if src == "Connecté":
        if st.button("Actualiser GLD", icon=":material/sync:", width="stretch") or not ss.get(
            "tried"
        ):
            ss.tried = True
            try:
                with st.spinner("Collecte et audit…"):
                    report = refresh()
                    ss.message = (
                        "" if report["publie"] else "Audit bloquant. Vérifier le dernier rapport."
                    )
            except Exception as exc:
                ss.message = str(exc)[:240]
    ss.source = "Connecté" if src == "Connecté" and LIVE.exists() else "Démo"
    ss.prices = read_prices(LIVE if ss.source == "Connecté" else DEMO)
    st.markdown(
        '<div class="sidefoot">Portefeuille simulé<br><b>100 000 USD</b> au départ</div>',
        unsafe_allow_html=True,
    )

if src == "Connecté" and ss.get("message"):
    st.warning(ss.message + " · Données affichées — " + ss.source)
if ss.source == "Connecté" and ss.prices.index[-1] < finalized():
    st.warning("La dernière clôture attendue manque. Prévisions historiques uniquement.")
identity = (ss.source, ss.mode, fingerprint(ss.prices))
if identity != ss.get("loaded"):
    try:
        with st.spinner("Comparaison des prévisions et contrôle du risque…"):
            if expert() and "saved_expert" in ss:
                set_result(*ss.saved_expert)
            else:
                from importlib.util import find_spec

                from src.experiments import exp_folder

                preset = DEFAULT.copy()
                if (exp_folder(ss.prices, preset) / "GRU/info.json").exists() or find_spec("torch"):
                    set_result(preset, ADVANCED, RISK_OPTIONS, 95)
                else:
                    set_result(preset, ["Ridge", "Random Forest", "MLP"], RISK_OPTIONS, 95)
                    ss.failures.append(
                        "Installer requirements-ml.txt pour entraîner les six modèles avancés sur cet historique."
                    )
        ss.loaded = identity
    except Exception as exc:
        ss.pop("saved_expert", None)
        st.error(str(exc))
        if page.title != "Données de marché":
            st.page_link(pages[1])
            st.stop()
page.run()
