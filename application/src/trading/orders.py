"""Ordres simulés. Une décision clôturée, une ouverture, une écriture par séance."""

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from filelock import FileLock

from src.common import key, read_json, save_json
from src.data.market import schedule
from src.trading.portfolio import initial, transact

NY, MA = "America/New_York", "Africa/Casablanca"
ACTIONS = {
    "buy": "Achat manuel",
    "sell": "Vente manuelle",
    "accept": "Signal accepté",
    "reject": "Signal refusé",
    "auto": "Automatique",
    "skip": "Aucun ordre",
}


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    opening: pd.Timestamp
    close: pd.Timestamp

    @property
    def cutoff(self):
        return self.opening - pd.Timedelta(minutes=1)

    @property
    def ready(self):
        return self.close + pd.Timedelta(minutes=20)

    def editable(self, now):
        return self.start <= now < self.cutoff


@lru_cache(maxsize=256)
def hours(decision, day):
    a, b = pd.Timestamp(decision), pd.Timestamp(day)
    if not a < b or b - a > pd.Timedelta(days=30):
        raise ValueError("Dates de séance invalides.")
    cal = schedule(a, b)
    if len(cal) != 2 or cal.index[0] != a or cal.index[1] != b:
        raise ValueError("La date cible doit être la prochaine séance de New York.")
    return Window(
        cal.market_close.iloc[0] + pd.Timedelta(minutes=20),
        cal.market_open.iloc[1],
        cal.market_close.iloc[1],
    )


def utc(value=None):
    return (
        pd.Timestamp.now(tz="UTC")
        if value is None
        else pd.Timestamp(value).tz_convert("UTC")
    )


def ticket(action, amount, state):
    if action not in ACTIONS:
        raise ValueError("Ordre inconnu.")
    if action == "buy" and not 0 < amount <= state["cash"]:
        raise ValueError("Le budget doit être positif et couvert par les liquidités.")
    if action == "sell" and (not 0 < amount <= state["qty"] or int(amount) != amount):
        raise ValueError("Vendre un nombre entier de parts détenues.")
    return dict(action=action, amount=amount if action in ("buy", "sell") else 0)


def snapshot(row, day, context):
    return dict(
        day=str(day.date()),
        decision=str(pd.Timestamp(row.decision).date()),
        row={k: float(row[k]) for k in ("mu", "sigma", "VaR", "ES")},
        context=context,
    )


def next_pending(signal, auto, now):
    w = hours(signal["decision"], signal["day"])
    if now < w.start:
        raise ValueError("La clôture de décision n'est pas encore validable.")
    action = "auto" if auto and w.editable(now) else "skip"
    return dict(
        **signal, order=dict(action=action, amount=0), submitted=now.isoformat()
    )


def preview(day):
    """Compte virtuel non enregistré avant la première décision."""
    return dict(
        state=initial(),
        journal=[],
        start=day,
        live=False,
        auto=False,
        pending=None,
        preview=True,
    )


def create(path, signal, live, auto, now=None):
    with FileLock(str(path) + ".lock"):
        if path.exists():
            raise ValueError("Portefeuille déjà créé. Actualisez la page.")
        w = hours(signal["decision"], signal["day"])
        stamp = utc(now)
        if live and stamp >= w.ready:
            raise ValueError("Actualisez les données avant de créer ce compte.")
        book = dict(
            state=initial(),
            journal=[],
            start=signal["day"],
            live=live,
            auto=auto,
            pending=next_pending(signal, auto, stamp) if live else None,
        )
        save_json(path, book)
        return book


def change(path, book, signal, action, amount=0, now=None):
    """Enregistrer ou remplacer une instruction connectée, sans utiliser un prix futur."""
    with FileLock(str(path) + ".lock"):
        current = read_json(path)
        if not current or key(current) != key(book) or not current["live"]:
            raise ValueError("Compte modifié. Rechargez le terminal.")
        p = current["pending"]
        if (p["day"], p["decision"]) != (signal["day"], signal["decision"]):
            raise ValueError("La séance a changé.")
        stamp = utc(now)
        if not hours(p["decision"], p["day"]).editable(stamp):
            raise ValueError("Fenêtre fermée. Aucun ordre rétroactif.")
        current["pending"] = dict(
            **signal,
            order=ticket(action, amount, current["state"]),
            submitted=stamp.isoformat(),
        )
        save_json(path, current)
        return current


def settle(path, book, signal, prices, action=None, amount=0, following=None, now=None):
    """Régler le ticket figé en connecté ou une décision de relecture en démo."""
    with FileLock(str(path) + ".lock"):
        current = read_json(path)
        if book.get("preview") and current is None:
            current = preview(signal["day"])
        if not current or key(current) != key(book):
            raise ValueError("Ce compte a été modifié. Rechargez le terminal.")
        current.pop("preview", None)
        live, journal = current["live"], current["journal"]
        state = current["state"]
        if live:
            if action is not None:
                raise ValueError("Ordre tardif interdit.")
            signal = current["pending"]
        day, prev = pd.Timestamp(signal["day"]), pd.Timestamp(signal["decision"])
        w = hours(signal["decision"], signal["day"])
        if (journal and journal[-1]["Date"] != signal["decision"]) or (
            not journal and current["start"] != signal["day"]
        ):
            raise ValueError("Séance déjà traitée ou intermédiaire absente.")
        if prev not in prices.index or day not in prices.index:
            raise ValueError("Attendez les données validées de cette séance.")
        if live:
            stamp = utc(now)
            if stamp < w.ready:
                raise ValueError(
                    "Attendez la clôture et le délai de validation de 20 minutes."
                )
            order = signal["order"]
            if order["action"] != "skip" and not w.editable(utc(signal["submitted"])):
                raise ValueError("Horodatage de l’ordre invalide.")
            if not following or following["decision"] != signal["day"]:
                raise ValueError("Prévision de la prochaine séance manquante.")
            current["pending"] = next_pending(following, current["auto"], stamp)
        else:
            order = ticket(action, amount, state)
        ctx = signal["context"]
        state, record = transact(
            state,
            day,
            dict(**signal["row"], decision=prev),
            float(prices.at[day, "Open"]),
            float(prices.at[day, "Close"]),
            float(prices.at[prev, "Close"]),
            ctx["method"],
            ctx["rule"],
            order,
        )
        record.update(
            Instruction=ACTIONS[order["action"]],
            Mode=ctx["mode"],
            Modèle=ctx["label"],
            Confiance=ctx["level"],
            Budget=order["amount"] if order["action"] == "buy" else None,
            Demandées=order["amount"] if order["action"] == "sell" else None,
            Soumission_UTC=signal.get("submitted"),
            Ouverture_NY=w.opening.tz_convert(NY).isoformat(),
            Clôture_NY=w.close.tz_convert(NY).isoformat(),
            Valorisation_UTC=stamp.isoformat() if live else None,
        )
        current["state"] = state
        journal.append(record)
        save_json(path, current)
        return current
