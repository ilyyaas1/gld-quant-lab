"""Le terminal et la stratégie automatique utilisent le même journal local."""

import math

import pandas as pd
import streamlit as st
from filelock import FileLock

from src.common import REPORTS, atomic, key, read_json, save_json
from src.data.market import finalized, next_session
from src.trading import orders
from src.trading.portfolio import START, paper_file, target
from src.ui import (
    download,
    graph,
    heading,
    method,
    money,
    pct,
    period,
    rule,
    selected,
    ss,
    stats,
    table,
)


def local(timestamp, zone):
    return timestamp.tz_convert(zone).strftime("%d/%m/%Y · %H:%M")


def context():
    return dict(
        label=selected(), mode=ss.mode, level=ss.level, method=method(), rule=rule()
    )


def run_action(function, *args):
    try:
        function(*args)
    except (ValueError, OSError, KeyError) as err:
        st.error(str(err))
    else:
        st.rerun()


def manage(path, book, mode):
    with st.expander("Gérer la simulation"):
        st.caption(
            "Le terminal et Paper trading partagent ce compte. La remise à zéro archive son historique."
        )
        confirm = st.checkbox("Confirmer la réinitialisation de ce portefeuille")
        if st.button("Réinitialiser", disabled=not confirm):
            with FileLock(str(path) + ".lock"):
                if key(read_json(path)) != key(book):
                    st.error("Compte modifié. Rechargez la page.")
                    st.stop()
                dest = REPORTS / "paper" / f"{mode}_{pd.Timestamp.now().value}.json"
                atomic(dest, path.read_bytes())
                path.unlink()
            st.rerun()


def setup(path, live, manual, available):
    stats(
        [
            ("Capital de départ", money(START), "Portefeuille virtuel"),
            ("Actif", "GLD", "Parts entières · USD"),
            ("Modèle", ss.model, ss.mode),
            ("Source", ss.source, "Compte local partagé"),
        ]
    )
    with st.container(border=True):
        st.subheader("Ouvrir la simulation")
        if live:
            st.write(
                "La prochaine ouverture est simulée après réception des prix validés. Aucun envoi à un courtier."
            )
            day = ss.risk.index[-1]
            auto = st.checkbox(
                "Suivre automatiquement les futurs signaux sans instruction manuelle",
                value=not manual,
            )
            if not auto:
                st.caption(
                    "Sans instruction, vous conservez vos parts et vos liquidités."
                )
            if (
                available.index[-1] != finalized()
                or ss.get("message")
                or day in ss.prices.index
            ):
                st.warning(
                    "Utilisez « Actualiser GLD » pour obtenir la dernière séance validée."
                )
                return
        else:
            st.write(
                "À chaque décision, avancez d’une séance historique. Vous pourrez changer de mode sans perdre vos parts."
            )
            count = st.selectbox(
                "Séances à rejouer",
                sorted(
                    {n for n in (5, 20, 60, 120, len(available)) if n <= len(available)}
                ),
            )
            day = available.index[-count]
            auto = False
        sig = orders.snapshot(ss.risk.loc[day], day, context())
        st.caption(f"Première séance cible · {day:%d/%m/%Y}  /  {selected()}")
        if st.button("Créer le portefeuille simulé", type="primary"):
            run_action(orders.create, path, sig, live, auto)


def timeline(w, live, stamp):
    if not live:
        status = "Relecture historique"
    elif w.editable(stamp):
        status = "Ordres modifiables"
    elif stamp < w.opening:
        status = "Ordres figés"
    elif stamp < w.close:
        status = "Séance en cours"
    elif stamp < w.ready:
        status = "Validation en attente"
    else:
        status = "Clôture passée"
    st.markdown(f"**{status}** · Séance principale de New York")
    if live:
        st.caption(
            f"Heure à l’affichage · New York {local(stamp, orders.NY)}  /  Casablanca {local(stamp, orders.MA)}"
        )
        st.button("Vérifier l’heure", icon=":material/schedule:")
    parts = [
        ("Fin des ordres", w.cutoff),
        ("Ouverture", w.opening),
        ("Clôture", w.close),
        ("Validation dès", w.ready),
    ]
    boxes = "".join(
        f"<div><span>{name}</span><b>{x.tz_convert(orders.NY):%H:%M} NY</b>"
        f"<small>{x.tz_convert(orders.MA):%H:%M} Casablanca</small></div>"
        for name, x in parts
    )
    st.markdown(f'<div class="session-times">{boxes}</div>', unsafe_allow_html=True)


def instruction(label, path, book, sig, action, amount=0, disabled=False, primary=True):
    if st.button(
        label,
        type="primary" if primary else "secondary",
        disabled=disabled,
        width="stretch",
        key=f"{action}-{sig['day']}-{book['live']}",
    ):
        if book["live"]:
            run_action(orders.change, path, book, sig, action, amount)
        else:
            run_action(orders.settle, path, book, sig, ss.prices, action, amount)


def panel(path, book, sig, manual):
    live = book["live"]
    if not manual:
        st.subheader("Stratégie automatique")
        st.write(
            "Appliquer le signal et les règles de dimensionnement à l’ouverture simulée."
        )
        instruction(
            "Programmer le signal" if live else "Rejouer la séance",
            path,
            book,
            sig,
            "auto",
        )
        st.page_link(
            "views/terminal.py",
            label="Acheter ou vendre manuellement",
            icon=":material/swap_horiz:",
        )
        return
    st.subheader("Signal de la stratégie")
    st.caption(
        "Accepter ajuste la position à la cible. Refuser conserve les parts, y compris si la stratégie propose une sortie."
    )
    instruction("Accepter le signal", path, book, sig, "accept")
    instruction("Refuser le signal", path, book, sig, "reject", primary=False)
    if not live:
        instruction("Passer cette séance", path, book, sig, "skip", primary=False)
    st.page_link(
        "views/strategy.py",
        label="Voir les règles et leurs résultats",
        icon=":material/tune:",
    )


def unavailable(reason):
    a, b = st.columns(2)
    with a, st.container(key="buyticket"):
        st.button("Acheter GLD", disabled=True, width="stretch")
    with b, st.container(key="sellticket"):
        st.button("Vendre GLD", disabled=True, width="stretch")
    st.info(reason)


def tickets(path, book, sig, price):
    state = book["state"]
    cfg = sig["context"]["rule"]
    suffix = sig["day"] + str(book["live"])
    qty = state["qty"]
    cash = max(0.0, math.floor(state["cash"] * 100) / 100)
    cap = cfg["cap"] / 100
    unit = price * (1 + cfg["slip"] / 100) * (1 + cfg["fee"] / 100)
    room = max(
        0,
        math.floor(
            (cap * state["value"] - qty * price) / (price + cap * (unit - price))
        ),
    )
    left, right = st.columns(2)
    with left, st.container(border=True, key="buyticket"):
        amount = st.number_input(
            "Budget d’achat (USD, frais inclus)",
            0.0,
            cash,
            min(10000.0, cash),
            step=100.0,
            key="buy" + suffix,
        )
        estimate = min(room, math.floor(amount / unit))
        instruction(
            "Acheter GLD", path, book, sig, "buy", amount, amount <= 0 or cap <= 0
        )
        if not cash or not amount:
            st.caption("Saisissez un budget positif dans la limite des liquidités.")
        elif not estimate:
            st.caption(
                "Au dernier cours, le budget ou le plafond ne permet pas l’achat d’une part."
            )
        else:
            st.caption(f"≈ {estimate} parts · coût estimé {money(estimate * unit)}")
        if cfg.get("locked"):
            st.warning(
                "Contrôle de couverture non satisfait. Un achat manuel déroge à la stratégie."
            )
    with right, st.container(border=True, key="sellticket"):
        n = st.number_input(
            "Parts à vendre",
            int(qty > 0),
            qty,
            qty,
            step=1,
            key="sell" + suffix,
            disabled=not qty,
        )
        instruction("Vendre GLD", path, book, sig, "sell", n, not qty)
        net = n * price * (1 - cfg["slip"] / 100) * (1 - cfg["fee"] / 100)
        st.caption(
            f"≈ {money(net)} nets · {qty - n} parts restantes"
            if qty
            else "Vente désactivée · aucune part GLD en portefeuille."
        )
    st.caption(
        f"Estimations à la clôture de {money(price)} · Commission {pct(cfg['fee'])} · Glissement {pct(cfg['slip'])} · Plafond {pct(cfg['cap'])}. "
        + (
            "Une nouvelle instruction remplace celle de cette séance avant 09 h 29 à New York."
            if book["live"]
            else "Chaque clic confirme la décision et avance d’une séance simulée."
        )
    )


def journal(log):
    if not log:
        return
    with st.container(border=True):
        st.subheader("Journal du portefeuille")
        data = pd.DataFrame(log).set_index("Date")
        data.index = pd.to_datetime(data.index)
        if len(log) > 1:
            graph({"Capital": data.Capital}, height=190, unit=" $", fill=True)
        cols = [
            "Instruction",
            "Ordre",
            "Quantité",
            "Exécution",
            "Clôture",
            "Parts",
            "Capital",
            "Commission",
            "Glissement",
            "Motif",
            "Mode",
        ]
        table(data[[c for c in cols if c in data]].sort_index(ascending=False).round(4))
        download("Exporter le journal complet", data, "paper_trading.csv")


def trading(path, book, manual):
    live, state, log = book["live"], book["state"], book["journal"]
    if live:
        pending = book["pending"]
        day = pd.Timestamp(pending["day"])
    else:
        day = next_session(log[-1]["Date"]) if log else pd.Timestamp(book["start"])
        if day > ss.prices.index[-1]:
            if manual:
                unavailable(
                    "Simulation terminée. Pour recommencer, ouvrez « Gérer la simulation » puis confirmez la réinitialisation."
                )
            else:
                st.success(
                    "Simulation terminée. Le journal complet est disponible ci-dessous."
                )
            return
    if day not in ss.risk.index:
        if manual:
            unavailable("Aucune prévision disponible pour cette séance.")
        st.warning(
            "La configuration ne couvre pas cette séance. Rétablissez la période du portefeuille."
        )
        return
    active = orders.snapshot(ss.risk.loc[day], day, context())
    w = orders.hours(active["decision"], active["day"])
    stamp = orders.utc()
    editable = not live or w.editable(stamp)
    sig = pending if not editable else active
    prev = pd.Timestamp(sig["decision"])
    price = float(ss.prices.at[prev, "Close"])
    ctx = sig["context"]
    row = sig["row"]
    weight, reason = target(row, ctx["rule"], ctx["method"], state, price)
    st.subheader(f"GLD · {money(price)}  /  Séance du {day:%d/%m/%Y}")
    if manual:
        if not editable:
            unavailable(
                "Ordres figés dès 09 h 29 à New York. Après la clôture validée, comptabilisez cette séance pour accéder à la suivante."
            )
        elif live and (ss.get("message") or ss.prices.index[-1] != prev):
            unavailable(
                "Actualisez GLD et validez la dernière clôture avant de passer un ordre."
            )
        else:
            tickets(path, book, active, price)
    timeline(w, live, stamp)
    if live:
        order = pending["order"]
        text = orders.ACTIONS[order["action"]]
        if order["action"] == "buy":
            text += " · " + money(order["amount"])
        if order["action"] == "sell":
            text += f" · {order['amount']} parts"
        st.info(
            f"Instruction enregistrée · {text} · {pending['context']['label']}. "
            + (
                "Séances suivantes en automatique."
                if book["auto"]
                else "Sans ordre futur, les parts sont conservées."
            )
        )
        if editable and order["action"] != "skip":
            instruction(
                "Annuler l’ordre et conserver les parts",
                path,
                book,
                active,
                "skip",
                primary=False,
            )
    left, right = st.columns([1.2, 1])
    with left, st.container(border=True):
        st.subheader(f"GLD · {money(price)}")
        st.caption(f"Clôture du {prev:%d/%m/%Y} · {ctx['label']}")
        graph(
            {"GLD": ss.prices.loc[:prev, "Close"].tail(60)},
            height=185,
            unit=" $",
            fill=True,
        )
        cols = st.columns(3)
        cols[0].metric("Prévision", pct(row["mu"]))
        cols[1].metric(f"VaR {ctx['level']} %", pct(row["VaR"]))
        cols[2].metric(f"ES {ctx['level']} %", pct(row["ES"]))
        diff = weight * state["value"] - state["qty"] * price
        label = (
            "Renforcer"
            if diff >= price
            else "Réduire"
            if diff <= -price
            else "Conserver"
        )
        st.markdown(
            f"**{label}** · Cible {pct(100 * weight)} ({money(weight * state['value'])})"
        )
        st.caption(reason + " · Estimation à la clôture. Risque journalier de GLD.")
    with right, st.container(border=True):
        if editable:
            if live and (ss.get("message") or ss.prices.index[-1] != prev):
                st.warning(
                    "Actualisez et validez la dernière clôture avant de donner un ordre."
                )
            else:
                panel(path, book, active, manual)
        else:
            st.subheader("Instruction figée")
            st.write(
                "Aucune modification après l’heure limite. L’ordre sera simulé au cours d’ouverture."
            )
            if stamp < w.ready or day not in ss.prices.index or ss.get("message"):
                st.info(
                    "Après la clôture et les 20 minutes de validation, cliquez sur « Actualiser GLD »."
                )
            else:
                later = ss.risk.loc[ss.risk.index > day]
                if later.empty:
                    st.info("La prévision suivante manque. Actualisez GLD.")
                elif st.button(
                    "Comptabiliser la séance", type="primary", width="stretch"
                ):
                    following = orders.snapshot(
                        later.iloc[0], later.index[0], context()
                    )
                    run_action(
                        orders.settle,
                        path,
                        book,
                        pending,
                        ss.prices,
                        None,
                        0,
                        following,
                    )


def render(manual):
    heading(
        "Trading Terminal" if manual else "Paper trading",
        "Simulation locale · Aucun argent réel · Même compte dans les deux modes",
    )
    live = ss.source == "Connecté"
    mode = "live" if live else "demo"
    if not manual:
        st.page_link(
            "views/terminal.py",
            label="Acheter / Vendre GLD · Trading Terminal",
            icon=":material/swap_horiz:",
        )
    if ss.get("requested") == "Connecté" and not live:
        if manual:
            unavailable("Ordres indisponibles en l’absence de données connectées.")
        st.warning(
            "Aucune donnée connectée disponible. Choisissez Démo pour rejouer l’historique."
        )
        return
    path = paper_file(mode)
    book = read_json(path)
    if not book:
        available = period("Test")
        if available.empty:
            if manual:
                unavailable(
                    "Sélectionnez des dates de test disponibles dans le laboratoire."
                )
            else:
                st.info("Sélectionnez des dates de test disponibles.")
            return
        if manual and not live:
            sizes = sorted(
                {n for n in (5, 20, 60, 120, len(available)) if n <= len(available)}
            )
            with st.expander("Durée de la démo · 5 séances par défaut"):
                last = ss.get("demo_count", 5)
                count = st.selectbox(
                    "Séances à rejouer",
                    sizes,
                    index=sizes.index(last) if last in sizes else 0,
                    key="terminal_count",
                )
                ss.demo_count = count
            book = orders.preview(str(available.index[-count].date()))
        else:
            setup(path, live, manual, available)
            if manual:
                unavailable(
                    "Créez le portefeuille connecté ci-dessus pour activer les ordres aux horaires autorisés."
                )
            return
    if not book.get("preview"):
        manage(path, book, mode)
    if "live" not in book:
        if live:
            st.warning(
                "Ancien compte connecté sans horodatages. Archivez-le avec Réinitialiser avant de poursuivre."
            )
            journal(book["journal"])
            return
        with FileLock(str(path) + ".lock"):
            book = read_json(path)
            book.update(live=False, auto=False)
            save_json(path, book)
    state, log = book["state"], book["journal"]
    stats(
        [
            ("Valeur du compte", money(state["value"]), "Capital initial 100 000 $"),
            ("Liquidités", money(state["cash"]), "Disponibles"),
            (
                "Parts GLD",
                state["qty"],
                "Coût moyen " + money(state["basis"])
                if state["qty"]
                else "Aucune position",
            ),
            (
                "Résultat net",
                money(state["value"] - START),
                pct(100 * (state["value"] / START - 1)),
            ),
        ]
    )
    if log:
        last = log[-1]
        text = (
            f"{last['Ordre']} · {abs(last['Quantité'])} parts à {money(last['Exécution'])}"
            if last["Quantité"]
            else last["Motif"]
        )
        st.success(
            f"{last['Date']} · {text} · {last['Parts']} parts en portefeuille · Commission {money(last['Commission'])}"
        )
        if "Ouverture_NY" in last:
            with st.expander("Vérifier la dernière séance"):
                opening = pd.Timestamp(last["Ouverture_NY"])
                close = pd.Timestamp(last["Clôture_NY"])
                st.write(
                    f"Décision du {last['Décision']} après clôture · {last['Instruction']} · {last['Mode']}"
                )
                if last.get("Soumission_UTC"):
                    submitted = pd.Timestamp(last["Soumission_UTC"])
                    st.caption(
                        f"Enregistrement · {local(submitted, orders.NY)} NY / {local(submitted, orders.MA)} Casablanca"
                    )
                st.write(
                    f"Ouverture · {local(opening, orders.NY)} NY / {local(opening, orders.MA)} Casablanca · {money(last['Ouverture'])}"
                )
                st.write(
                    f"Clôture · {local(close, orders.NY)} NY / {local(close, orders.MA)} Casablanca · {money(last['Clôture'])}"
                )
                st.caption(
                    f"{last['Motif']} · Glissement {money(last['Glissement'])} · Capital {money(last['Capital'])}"
                )
    try:
        trading(path, book, manual)
    except (ValueError, KeyError) as exc:
        st.error("Vérifiez les données de séance. " + str(exc))
    journal(log)
