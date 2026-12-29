from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src.common import LIVE, REPORTS, ROOT, atomic, save_json

OHLC = ["Open", "High", "Low", "Close"]
FIELDS = OHLC + ["Volume"]
NY = "America/New_York"


@lru_cache(maxsize=32)
def schedule(start, end):
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)


def next_session(day):
    start = pd.Timestamp(day) + pd.Timedelta(days=1)
    return schedule(start, start + pd.Timedelta(days=15)).index[0]


def read_prices(path):
    frame = pd.read_csv(path, parse_dates=["Date"])
    return frame.set_index("Date")[FIELDS].sort_index()


def audit(frame, first=None, last=None):
    required = ["Date", *FIELDS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Colonnes absentes — " + ", ".join(sorted(missing)))
    data = frame[required].copy().reset_index(drop=True)
    dates = pd.to_datetime(data.Date.astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    if dates.notna().sum() == 0:
        raise ValueError("Aucune date lisible.")
    start = pd.Timestamp(first) if first is not None else dates.min()
    end = pd.Timestamp(last) if last is not None else dates.max()
    if start > end or start.year < 2004 or end.year > 2100:
        raise ValueError("Période GLD incohérente.")
    sessions = schedule(start, end).index
    prices = data[FIELDS].apply(pd.to_numeric, errors="coerce")
    problems = pd.Series("", index=data.index)
    checks = {
        "Date illisible": dates.isna(),
        "Hors calendrier ou période": dates.notna() & ~dates.isin(sessions),
        "Valeur manquante ou infinie": ~np.isfinite(prices).all(axis=1),
        "Prix non positif": (prices[OHLC] <= 0).any(axis=1),
        "Bornes OHLC incohérentes": (prices.High < prices[["Open", "Low", "Close"]].max(axis=1))
        | (prices.Low > prices[["Open", "High", "Close"]].min(axis=1)),
        "Volume invalide": (prices.Volume < 0) | (prices.Volume % 1 != 0),
    }
    distinct = prices.assign(Date=dates).drop_duplicates()
    conflicts = distinct.loc[distinct.Date.duplicated(False), "Date"]
    checks["Versions contradictoires"] = dates.isin(conflicts)
    checks["Ligne répétée"] = dates.duplicated() & ~dates.isin(conflicts)
    for reason, mask in checks.items():
        problems.loc[mask] += reason + " · "
    bad = data[problems != ""].copy()
    bad["Motif"] = problems.loc[bad.index].str.rstrip(" ·")
    clean = prices[problems == ""].copy()
    clean.index = pd.DatetimeIndex(dates.loc[clean.index], name="Date")
    clean = clean.sort_index()
    gaps = sessions.difference(clean.index)
    info = {
        "lignes": len(frame),
        "valides": len(clean),
        "rejets": len(bad),
        "volume_nul": int((clean.Volume == 0).sum()),
        "manquantes": gaps.strftime("%Y-%m-%d").tolist(),
        "ordre_corrige": not dates.dropna().is_monotonic_increasing,
    }
    return clean, bad, info


def finalized(now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    local = now.tz_convert(NY).tz_localize(None).normalize()
    hours = schedule(local - pd.Timedelta(days=14), local)
    return hours.index[hours.market_close + pd.Timedelta(minutes=20) <= now][-1]


def ingest(frame, source, last=None, first=None):
    from filelock import FileLock

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    atomic(ROOT / "data/raw" / f"{stamp}.csv", frame.to_csv(index=False))
    clean, bad, info = audit(frame, first, last)
    info.update(source=source, acq_utc=stamp)
    atomic(ROOT / "data/quarantine" / f"{stamp}.csv", bad.to_csv(index=False))
    blocked = info["manquantes"] or (bad.Motif != "Ligne répétée").any() or len(clean) < 2
    info["publie"] = not bool(blocked)
    with FileLock(str(LIVE) + ".lock"):
        if not blocked:
            if LIVE.exists():
                old = read_prices(LIVE)
                idx = clean.index.intersection(old.index)
                revised = ~np.isclose(clean.loc[idx], old.loc[idx], rtol=1e-8, atol=1e-9).all(
                    axis=1
                )
                info["revisions"] = idx[revised].strftime("%Y-%m-%d").tolist()
            atomic(LIVE, clean.to_csv())
        save_json(REPORTS / "audit" / f"{stamp}.json", info)
        save_json(REPORTS / "audit/dernier.json", info)
    return info


def refresh():
    import yfinance as yf

    end = finalized()
    # Relecture complète pour suivre les corrections et les ajustements de prix.
    data = yf.Ticker("GLD").history(
        start="2018-01-01",
        end=str((end + pd.Timedelta(days=1)).date()),
        interval="1d",
        auto_adjust=True,
        actions=False,
        timeout=12,
    )
    if data.empty:
        raise RuntimeError("Aucun cours reçu de Yahoo Finance. Réessayer ou utiliser la démo.")
    data.index = data.index.tz_localize(None).normalize()
    return ingest(data.reset_index(), "Yahoo Finance · GLD ajusté", end, "2018-01-01")


def quote():
    import yfinance as yf

    bars = yf.Ticker("GLD").history(
        period="5d", interval="1m", auto_adjust=False, prepost=False, timeout=8
    )
    if bars.empty:
        raise ValueError("Cours intrajournalier indisponible.")
    bar = bars.index[-1].tz_convert(NY)
    price = float(bars.Close.iloc[-1])
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Dernier prix invalide.")
    return price, bar.strftime("%d/%m/%Y · %H:%M NY")
