import math

import numpy as np
import pandas as pd
from filelock import FileLock

from src.common import CONFIG, ROOT, read_json, save_json

FIXED = "Fixe"
DYNAMIC = "Dynamique"
HOLD = "Achat et conservation"
CASH = "Liquidités"
START = float(CONFIG["capital"])
BASE_RULE = dict(
    threshold=0.0,
    fixed=50.0,
    cap=100.0,
    budget=1.0,
    measure="VaR",
    fee=float(CONFIG["fee_pct"]),
    slip=float(CONFIG["slippage_pct"]),
    stop=0.0,
    take=0.0,
    locked=False,
)


def initial():
    return dict(cash=START, qty=0, basis=0.0, value=START)


def target(row, rule, method, account=None, last=None):
    if method == CASH:
        return 0.0, "Liquidités"
    if method == HOLD:
        return 1.0, "Conservation de GLD"
    if rule.get("locked"):
        return 0.0, "Contrôle de couverture non satisfait"
    if account and account["qty"] > 0 and last is not None:
        change = 100 * (last / account["basis"] - 1)
        if rule["stop"] > 0 and change <= -rule["stop"]:
            return 0.0, "Stop sur clôture"
        if rule["take"] > 0 and change >= rule["take"]:
            return 0.0, "Prise de gain sur clôture"
    if row["mu"] <= rule["threshold"]:
        return 0.0, "Prévision sous le seuil ou égale au seuil"
    if method == FIXED:
        return min(rule["fixed"], rule["cap"]) / 100, "Signal actif · poids fixe"
    measure = rule["measure"]
    # VaR et ES sont en points de rendement log. La conversion de l’ES est une approximation.
    loss = float(row[measure])
    risk = loss if measure == "sigma" else -100 * math.expm1(-max(loss, 0) / 100)
    weight = min(1.0, rule["cap"] / 100, rule["budget"] / max(risk, 1e-12))
    return weight, "Signal actif · budget de risque"


def transact(state, day, row, opening, closing, previous, method, rule, order=None):
    if pd.Timestamp(row["decision"]) >= pd.Timestamp(day):
        raise ValueError("Date de décision postérieure ou égale à la séance cible.")
    if (
        min(opening, closing, previous) <= 0
        or not np.isfinite([opening, closing, previous]).all()
    ):
        raise ValueError("Prix invalide.")
    weight, reason = target(row, rule, method, state, previous)
    qty, cash, basis = state["qty"], state["cash"], state["basis"]
    before = cash + qty * opening
    slip = rule["slip"] / 100
    fee = rule["fee"] / 100
    requested = math.floor(weight * before / opening)
    if method == HOLD and qty:
        requested = qty
    maximum = math.floor(cash / (opening * (1 + slip) * (1 + fee)))
    delta = min(requested - qty, maximum)
    if order is not None:
        action = order["action"]
        if action == "buy":
            budget = float(order["amount"])
            if not 0 < budget <= cash:
                raise ValueError("Budget supérieur au solde ou invalide.")
            affordable = math.floor(budget / (opening * (1 + slip) * (1 + fee)))
            # Le plafond inclut le coût de l'ordre dans le capital net à l'ouverture.
            cap = min(1.0, max(0, rule["cap"] / 100))
            unit_cost = opening * ((1 + slip) * (1 + fee) - 1)
            limit = math.floor(
                (cap * before - qty * opening) / (opening + cap * unit_cost)
            )
            delta = max(0, min(affordable, limit))
            reason = (
                "Achat manuel"
                if delta
                else "Budget ou plafond insuffisant à l’ouverture"
            )
        elif action == "sell":
            amount = order["amount"]
            if not 0 < amount <= qty or int(amount) != amount:
                raise ValueError("Quantité de vente invalide.")
            delta = -int(amount)
            reason = "Vente manuelle"
        elif action in ("reject", "skip"):
            delta = 0
            reason = "Signal refusé" if action == "reject" else "Aucun ordre"
        elif action not in ("accept", "auto"):
            raise ValueError("Instruction inconnue.")
    traded = abs(delta) * opening
    execution = opening * (1 + np.sign(delta) * slip)
    commission = abs(delta) * execution * fee
    cash = float(cash - delta * execution - commission)
    if delta > 0:
        basis = float((basis * qty + delta * execution + commission) / (qty + delta))
    qty += delta
    if qty == 0:
        basis = 0.0
    if cash < -1e-6 or qty < 0:
        raise ValueError("Position ou liquidités négatives.")
    value = float(cash + qty * closing)
    record = dict(
        Date=str(pd.Timestamp(day).date()),
        Décision=str(pd.Timestamp(row["decision"]).date()),
        Ordre="Achat" if delta > 0 else "Vente" if delta < 0 else "Maintien",
        Motif=reason,
        Prévision=float(row["mu"]),
        VaR=float(row["VaR"]),
        ES=float(row["ES"]),
        Cible=100 * weight,  # Cible de la stratégie, même si elle est refusée.
        Clôture=float(closing),
        Ouverture=float(opening),
        Exécution=float(execution) if delta else None,
        Quantité=delta,
        Parts=qty,
        Commission=float(commission),
        Glissement=traded * slip,
        Négocié=traded,
        Liquidités=cash,
        Capital=value,
        Exposition=100 * qty * closing / value,
        Variation=value / state["value"] - 1,
    )
    return dict(cash=cash, qty=qty, basis=basis, value=value), record


def simulate(prices, risk, rule, method):
    state = initial()
    log = []
    for row in risk.to_dict("records"):
        day = risk.index[len(log)]
        state, record = transact(
            state,
            day,
            row,
            float(prices.at[day, "Open"]),
            float(prices.at[day, "Close"]),
            float(prices.at[row["decision"], "Close"]),
            method,
            rule,
        )
        log.append(record)
    frame = pd.DataFrame(log)
    frame.index = pd.to_datetime(frame.pop("Date"))
    frame["Drawdown"] = 100 * (
        frame.Capital / frame.Capital.cummax().clip(lower=START) - 1
    )
    return frame


def metrics(journal):
    r = journal.Variation
    vol = r.std(ddof=0)
    worst = -r.quantile(0.05)
    return {
        "Capital ($)": journal.Capital.iloc[-1],
        "Net (%)": 100 * (journal.Capital.iloc[-1] / START - 1),
        "Annualisé (%)": 100
        * ((journal.Capital.iloc[-1] / START) ** (252 / len(r)) - 1),
        "Repli max (%)": journal.Drawdown.min(),
        "Vol. annuelle (%)": vol * np.sqrt(252) * 100,
        "Sharpe": r.mean() / vol * np.sqrt(252) if vol > 1e-12 else 0.0,
        "Exposition (%)": journal.Exposition.mean(),
        "Ordres": int((journal.Quantité != 0).sum()),
        "Coûts ($)": (journal.Commission + journal.Glissement).sum(),
        "Rotation (×)": journal.Négocié.sum() / journal.Capital.mean(),
        "Pire jour (%)": 100 * r.min(),
        "VaR hist. 95 (%)": 100 * worst,
        "ES hist. 95 (%)": -100 * r[r <= -worst].mean(),
    }


def paper_file(mode):
    return ROOT / "data" / ("paper_" + mode + ".json")


def advance(mode, prices, risk, rule, method, identifier, day):
    # Compatibilité avec les relectures de démo hors interface.
    if mode != "demo":
        raise ValueError(
            "Utiliser le terminal avec contrôle horaire pour le mode connecté."
        )
    path = paper_file(mode)
    with FileLock(str(path) + ".lock"):
        book = read_json(path, {"id": identifier, "state": initial(), "journal": []})
        if book["id"] != identifier:
            raise ValueError(
                "Configuration différente. Restaurer le scénario actif ou réinitialiser."
            )
        date = str(day.date())
        if book["journal"] and date <= book["journal"][-1]["Date"]:
            return book
        row = risk.loc[day]
        if book["journal"] and str(row.decision.date()) != book["journal"][-1]["Date"]:
            raise ValueError("Séances intermédiaires absentes.")
        state, record = transact(
            book["state"],
            day,
            row,
            float(prices.at[day, "Open"]),
            float(prices.at[day, "Close"]),
            float(prices.at[row.decision, "Close"]),
            method,
            rule,
        )
        book.update(state=state)
        book["journal"].append(record)
        save_json(path, book)
        return book
