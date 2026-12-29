from html import escape

import plotly.graph_objects as go
import streamlit as st

from src.common import CONFIG
from src.experiments import fingerprint, train
from src.risk.engine import FAMILIES, LAWS
from src.trading.portfolio import BASE_RULE, DYNAMIC, START

GREEN, GOLD, RED = "#137662", "#bd8a31", "#bb5445"
PALETTE = [GREEN, GOLD, "#6883a5", "#8d9b99", "#834c75", "#c9663e"]
RISK_OPTIONS = [(f, l, 1, 1) for f in FAMILIES for l in LAWS]
ss = st.session_state


def fmt(val, digits=2):
    return f"{val:,.{digits}f}".replace(",", " ").replace(".", ",")


def money(val):
    return fmt(val) + " $"


def pct(val):
    return fmt(val) + " %"


def heading(title, subtitle=""):
    date = ss.prices.index[-1].strftime("%d/%m/%Y")
    st.markdown(
        f'<div class="topline"><div class="kicker">GLD &nbsp; / &nbsp; SPDR Gold Shares</div><div class="status"><i class="dot"></i>{ss.source} · Clôture du {date}</div></div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def stats(items):
    boxes = ""
    for entry in items:
        label, value, detail = map(lambda s: escape(str(s)), entry[:3])
        style = entry[3] if len(entry) > 3 else ""
        boxes += f'<div class="stat"><div class="label">{label}</div><div class="value {style}">{value}</div><div class="note">{detail}</div></div>'
    st.markdown(f'<div class="mgrid">{boxes}</div>', unsafe_allow_html=True)


def graph(lines, height=300, unit="", fill=False, colors=None, markers=None, key=None):
    fig = go.Figure()
    colors = colors or PALETTE
    for i, (name, series) in enumerate(lines.items()):
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=name,
                mode="lines",
                line=dict(width=2 if i == 0 else 1.7, color=colors[i % len(colors)]),
                fill="tozeroy" if i == 0 and fill else None,
                fillcolor="rgba(25,135,106,.08)",
                hovertemplate="%{y:,.3f}" + unit + "<extra>" + name + "</extra>",
            )
        )
    if markers is not None:
        fig.add_trace(
            go.Scatter(
                x=markers.index,
                y=markers.values,
                mode="markers",
                name="Dépassement",
                marker=dict(size=7, color=RED),
            )
        )
    if fill and len(lines) == 1:
        s = next(iter(lines.values()))
        pad = max(0.0001, (s.max() - s.min()) * 0.1)
        fig.update_yaxes(range=[s.min() - pad, s.max() + pad])
    fig.update_layout(
        template="none",
        height=height,
        margin=dict(l=66, r=12, t=10, b=54 if len(lines) > 1 else 30),
        hovermode="x unified",
        showlegend=len(lines) > 1,
        legend=dict(orientation="h", y=-0.15, x=0, font_size=11),
        font=dict(color="#697c78", size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=", ",
    )
    fig.update_yaxes(
        gridcolor="#e6ebe8", showgrid=True, zerolinecolor="#bbc9c3", ticksuffix=unit, nticks=6
    )
    fig.update_xaxes(showgrid=False, nticks=6)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False}, key=key)


def download(label, frame, file):
    st.download_button(
        label, frame.to_csv().encode("utf-8-sig"), file, "text/csv", icon=":material/download:"
    )


def table(frame, **kw):
    st.dataframe(frame, width="stretch", **kw)


def signal_card(forecast, day, weight, reason, capital=START):
    title = "Position cible" if weight > 0 else "Liquidités"
    rows = [
        ("Exposition", pct(weight * 100)),
        ("Montant cible", money(weight * capital)),
        ("Rendement prévu", pct(forecast.mu)),
        ("Volatilité", pct(forecast.sigma)),
        ("Modèle", ss.model),
    ]
    content = "".join(
        f'<div class="detail"><span>{k}</span><b>{escape(str(v))}</b></div>' for k, v in rows
    )
    st.markdown(
        f'<div class="signal"><div class="kicker">Séance du {day:%d/%m/%Y}</div><div class="price">{title}</div><div class="desc">{escape(reason)}</div>{content}</div>',
        unsafe_allow_html=True,
    )


def set_result(cfg, names, risks, level, progress=None):
    ranking, risk, info, params, failures = train(ss.prices, cfg, names, risks, progress, level)
    ss.update(
        cfg=cfg,
        names=names,
        risks=risks,
        level=level,
        ranking=ranking,
        risk=risk,
        info=info,
        params=params,
        failures=failures,
        model=ranking.iloc[0]["Modèle"],
        busy_id=fingerprint(ss.prices),
    )


def expert():
    return ss.mode == "Expert"


def selected():
    row = ss.ranking.iloc[0]
    return f"{ss.model} · {row.Risque}({row.p},{row.q}) · {row.Distribution}"


def period(which):
    data = ss.risk.dropna(subset=["real"])
    return (
        data.loc[data.index < ss.cfg["test"]]
        if which == "Validation"
        else data.loc[ss.cfg["test"] :]
    )


def rule():
    if expert():
        return ss.expert_rule.copy()
    default = BASE_RULE.copy()
    default["budget"] = CONFIG["profiles"][ss.profile]
    default["locked"] = not bool(ss.ranking.iloc[0].Admis)
    return default


def method():
    return ss.method if expert() else DYNAMIC


def notices():
    if ss.failures:
        with st.expander(f"{len(ss.failures)} ajustement(s) indisponible(s)"):
            for issue in ss.failures:
                st.write(issue)
    if not ss.ranking.iloc[0].Admis:
        st.warning(
            "La VaR échoue aux contrôles de validation. En mode Investisseur, le portefeuille reste en liquidités."
        )
