import io

import pandas as pd
from filelock import FileLock

from src.common import ART, atomic, key, read_json, save_json
from src.models.engine import build, monthly_forecasts, optimize
from src.risk.engine import diag, measures, rank, scores, variance


def fingerprint(prices):
    # Un même CSV doit retrouver ses prévisions sous Windows et Linux.
    from hashlib import sha256

    content = prices.astype(float).to_csv(float_format="%.7f", lineterminator="\n")
    return sha256(content.encode("utf8")).hexdigest()[:20]


def exp_folder(prices, cfg):
    return ART / key([fingerprint(prices), cfg])


def read_frame(path):
    return pd.read_csv(path, index_col=0, parse_dates=["Date", "decision"])


def train(prices, cfg, names, risks, progress=None, level=95):
    folder = exp_folder(prices, cfg)
    folder.mkdir(exist_ok=True)
    data = None
    failures = []
    results = {}
    with FileLock(str(folder / "training.lock"), timeout=120):
        save_json(folder / "settings.json", cfg)
        for j, name in enumerate(names):
            if progress:
                progress(j / len(names), name)
            model_dir = folder / name
            model_dir.mkdir(exist_ok=True)
            try:
                if not (model_dir / "info.json").exists():
                    import joblib

                    if data is None:
                        data = build(prices, cfg)
                    selected, result, trials = optimize(name, data, cfg)
                    if cfg.get("monthly"):
                        result = monthly_forecasts(name, data, selected, result)
                    frame, metrics, model, scaler, history = result
                    err = (
                        frame.loc[frame.index < cfg["validation"], "real"]
                        - frame.loc[frame.index < cfg["validation"], "mu"]
                    )
                    diagnostics = diag(err)
                    buf = io.BytesIO()
                    if name in ["RNN", "LSTM", "GRU", "BiLSTM"]:
                        import torch

                        torch.save(model, buf)
                        atomic(model_dir / "weights.pt", buf.getvalue())
                        buf = io.BytesIO()
                        model = None
                    joblib.dump((model, scaler), buf)
                    atomic(model_dir / "fit.joblib", buf.getvalue())
                    atomic(model_dir / "returns.csv", frame.to_csv())
                    save_json(
                        model_dir / "info.json",
                        dict(
                            metrics=metrics,
                            params=selected,
                            history=history,
                            trials=trials,
                            diagnostics=diagnostics,
                        ),
                    )
                frame = read_frame(model_dir / "returns.csv")
            except Exception as exc:
                if isinstance(exc, ModuleNotFoundError):
                    failures.append(
                        f"{name} · Installer requirements-ml.txt pour activer {exc.name}."
                    )
                elif isinstance(exc, (ImportError, OSError)) and (
                    "DLL" in str(exc) or "Application Control" in str(exc)
                ):
                    failures.append(
                        f"{name} · Bibliothèque native indisponible. "
                        "Revenez aux réglages de la démo ou choisissez Ridge. "
                        f"Détail : {exc}"
                    )
                else:
                    failures.append(f"{name} · {exc}")
                continue
            for family, law, p, q in risks:
                tag = f"{family}_{law}_{p}_{q}"
                path = model_dir / (tag + ".csv")
                try:
                    if not path.with_suffix(".json").exists():
                        out, params = variance(frame, cfg, family, law, p, q)
                        atomic(path, out.to_csv())
                        save_json(path.with_suffix(".json"), params)
                    params = read_json(path.with_suffix(".json"))
                    risk = measures(read_frame(path), params.get("nu"), level)
                    stats = scores(risk.loc[risk.index < cfg["test"]], level)
                    results[(name, family, law, p, q)] = (stats, risk, params)
                except Exception as exc:
                    failures.append(f"{name} · {tag} · {exc}")
    if not results:
        raise ValueError(" | ".join(failures[:3]) or "Aucune combinaison sélectionnée.")
    rows = [
        dict(Modèle=n, Risque=f, Distribution=l, p=p, q=q, **v[0])
        for (n, f, l, p, q), v in results.items()
    ]
    ranking = rank(pd.DataFrame(rows))
    best = tuple(ranking.iloc[0][["Modèle", "Risque", "Distribution", "p", "q"]])
    info = read_json(folder / best[0] / "info.json")
    return ranking, results[best][1], info, results[best][2], failures
