import numpy as np
import pandas as pd

from src.common import CONFIG
from src.data.market import next_session

BASE = ["Rendement", "Volatilité", "Amplitude", "Volume relatif"]
FEATURES = BASE + [
    "Momentum",
    "Écart à la moyenne",
    "RSI",
    "MACD",
    "Volatilité longue",
    "Volatilité GARCH",
]
RECURRENT = ["RNN", "LSTM", "GRU", "BiLSTM"]
ADVANCED = RECURRENT + ["XGBoost", "Prophet"]
MODELS = (
    ["Ridge", "Random Forest", "MLP"]
    + ADVANCED
    + ["Naïf zéro", "Moyenne", "ARIMA", "SARIMA", "SARIMAX"]
)
DEFAULT = {k: CONFIG[k] for k in ["start", "tune", "calibration", "validation", "test"]}
DEFAULT.update(
    features=BASE,
    lag=1,
    vol=5,
    volume=20,
    momentum=5,
    average=20,
    rsi=14,
    window=5,
    units=8,
    layers=1,
    dropout=0.0,
    epochs=20,
    batch=32,
    lr=0.001,
    patience=5,
    trees=80,
    depth=3,
    alpha=1.0,
    order=[1, 0, 1],
    season=5,
    trials=1,
)


class FeatureScaler:
    """Standardiser les entrées avec les statistiques de l'apprentissage uniquement."""

    def fit(self, inputs):
        x = np.asarray(inputs, dtype=float)
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, inputs):
        return (np.asarray(inputs, dtype=float) - self.mean_) / self.scale_


class NumpyRidge:
    """Ridge par moindres carrés augmentés, avec intercept non pénalisé."""

    def __init__(self, alpha):
        self.alpha = float(alpha)
        if self.alpha < 0 or not np.isfinite(self.alpha):
            raise ValueError("La pénalité Ridge doit être positive ou nulle et finie.")

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        center = x.mean(axis=0)
        n = x.shape[1]
        design = np.vstack((x - center, np.sqrt(self.alpha) * np.eye(n)))
        target = np.concatenate((y - y.mean(), np.zeros(n)))
        self.coef_ = np.linalg.lstsq(design, target, rcond=None)[0]
        self.intercept_ = y.mean() - center @ self.coef_
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


def build(prices, cfg):
    close = prices.Close
    r = 100 * np.log(close / close.shift())
    f = pd.DataFrame(index=prices.index)
    f["Rendement"] = r.shift(cfg["lag"] - 1)
    f["Volatilité"] = r.rolling(cfg["vol"]).std()
    f["Amplitude"] = 100 * np.log(prices.High / prices.Low)
    f["Volume relatif"] = prices.Volume / prices.Volume.shift().rolling(cfg["volume"]).median()
    f["Momentum"] = 100 * np.log(close / close.shift(cfg["momentum"]))
    f["Écart à la moyenne"] = 100 * (close / close.rolling(cfg["average"]).mean() - 1)
    win = cfg["rsi"]
    avg_abs = r.abs().rolling(win).mean()
    f["RSI"] = 100 * r.clip(lower=0).rolling(win).mean() / avg_abs.replace(0, np.nan)
    f["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    f["Volatilité longue"] = r.rolling(20).std()
    if "Volatilité GARCH" in cfg["features"]:
        from arch import arch_model

        # Réestimation périodique, en utilisant seulement les clôtures déjà observées.
        vals = np.full(len(r), np.nan)
        for i in range(252, len(r), 63):
            past = r.iloc[1 : i + 1]
            fit = arch_model(past, mean="Zero", p=1, q=1).fit(disp="off")
            w, a, b = fit.params
            var = fit.conditional_volatility.iloc[-1] ** 2
            for j in range(i, min(i + 63, len(r))):
                var = w + a * r.iloc[j] ** 2 + b * var
                vals[j] = np.sqrt(var)
        f["Volatilité GARCH"] = vals
    # Les entrées de la clôture t sont étiquetées par la séance cible t+1.
    f = f[cfg["features"]].replace([np.inf, -np.inf], np.nan)
    f["decision"] = prices.index
    f.index = prices.index[1:].append(pd.DatetimeIndex([next_session(prices.index[-1])]))
    f.index.name = "Date"
    f["real"] = r.reindex(f.index)
    data = f.loc[cfg["start"] :].dropna(subset=cfg["features"])
    if data.empty or data.index[-1] != f.index[-1] or len(data) != len(f.loc[data.index[0] :]):
        raise ValueError(
            "Variables discontinues. Vérifier les volumes, la période ou les indicateurs."
        )
    return data


def recurrent(name, cfg, x, y, train, tune):
    import torch
    from torch import nn

    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(1)
    size = cfg["units"]
    layers = cfg["layers"]
    cls = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM, "BiLSTM": nn.LSTM}[name]
    cell = cls(
        x.shape[2], size, num_layers=layers, batch_first=True, bidirectional=name == "BiLSTM"
    )
    head = nn.Sequential(
        nn.Dropout(cfg["dropout"]), nn.Linear(size * (2 if name == "BiLSTM" else 1), 1)
    )
    params = list(cell.parameters()) + list(head.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    xx = torch.tensor(x, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.float32)

    def forward(rows):
        _, h = cell(xx[rows])
        if isinstance(h, tuple):
            h = h[0]
        state = torch.cat([h[-2], h[-1]], dim=1) if name == "BiLSTM" else h[-1]
        return head(state).flatten()

    best, wait = np.inf, 0
    history = []
    for epoch in range(cfg["epochs"]):
        head.train()
        cell.train()
        for rows in np.array_split(
            np.random.default_rng(42 + epoch).permutation(np.where(train)[0]),
            max(1, int(np.ceil(train.sum() / cfg["batch"]))),
        ):
            optimizer.zero_grad()
            loss = ((forward(rows) - yy[rows]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        cell.eval()
        head.eval()
        with torch.no_grad():
            mae = float((forward(tune) - yy[tune]).abs().mean())
            history.append([float((forward(train) - yy[train]).abs().mean()), mae])
            if mae < best:
                best, wait = mae, 0
                state = {
                    k: v.detach().clone()
                    for k, v in nn.ModuleList([cell, head]).state_dict().items()
                }
            else:
                wait += 1
            if wait >= cfg["patience"]:
                break
    nn.ModuleList([cell, head]).load_state_dict(state)
    with torch.no_grad():
        pred = forward(slice(None)).numpy()
    return pred, state, history


def fit_model(name, data, cfg):
    from time import perf_counter

    tic = perf_counter()
    n = cfg["window"]
    frame = data.iloc[n - 1 :].copy()
    train = frame.index < cfg["tune"]
    tune = (frame.index >= cfg["tune"]) & (frame.index < cfg["calibration"])
    if min(train.sum(), tune.sum()) < 35:
        raise ValueError("Prévoir au moins 35 séances utilisables dans chaque période de modèle.")
    scaler = FeatureScaler().fit(data.loc[data.index < cfg["tune"], cfg["features"]])
    features = scaler.transform(data[cfg["features"]])
    x = features[n - 1 :]
    y = frame.real.to_numpy()
    model = None
    history = []
    if name in RECURRENT:
        windows = (
            np.lib.stride_tricks.sliding_window_view(features, n, axis=0).swapaxes(1, 2).copy()
        )
        pred, model, history = recurrent(name, cfg, windows, y, train, tune)
    elif name in ["Naïf zéro", "Moyenne"]:
        pred = np.full(len(frame), 0 if name == "Naïf zéro" else y[train].mean())
    elif name in ["ARIMA", "SARIMA", "SARIMAX"]:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        exog = x if name == "SARIMAX" else None
        seasonal = (1, 0, 0, cfg["season"]) if name != "ARIMA" else (0, 0, 0, 0)
        model = SARIMAX(
            y[train],
            exog=None if exog is None else x[train],
            order=tuple(cfg["order"]),
            seasonal_order=seasonal,
            trend="c",
        ).fit(disp=False)
        pred = model.apply(y, exog=exog, refit=False).get_prediction().predicted_mean
    elif name == "Prophet":
        from prophet import Prophet

        reg = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
        reg["ds"] = frame.index
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=0,
            changepoint_prior_scale=cfg.get("trend", 0.05),
        )
        for col in reg.columns[:-1]:
            model.add_regressor(col)
        model.fit(reg.loc[train].assign(y=y[train]), seed=42)
        pred = model.predict(reg).yhat.to_numpy()
    else:
        if name == "Ridge":
            model = NumpyRidge(alpha=cfg["alpha"])
        elif name == "Random Forest":
            from sklearn.ensemble import RandomForestRegressor

            model = RandomForestRegressor(
                n_estimators=cfg["trees"], max_depth=cfg["depth"], random_state=42, n_jobs=1
            )
        elif name == "MLP":
            from sklearn.neural_network import MLPRegressor

            model = MLPRegressor(
                hidden_layer_sizes=(cfg["units"],) * cfg["layers"],
                alpha=cfg["alpha"],
                max_iter=500,
                solver="lbfgs",
                activation="tanh",
                random_state=42,
            )
        elif name == "XGBoost":
            from xgboost import XGBRegressor

            model = XGBRegressor(
                n_estimators=cfg["trees"],
                max_depth=cfg["depth"],
                learning_rate=cfg.get("eta", 0.035),
                random_state=42,
                n_jobs=1,
            )
        else:
            raise ValueError(name)
        model.fit(x[train], y[train])
        pred = model.predict(x)
    if not np.isfinite(pred).all():
        raise ValueError("Prévisions non finies.")
    frame["mu"] = pred
    err = pred[tune] - y[tune]
    metrics = dict(
        MAE=float(np.abs(err).mean()),
        RMSE=float(np.mean(err**2) ** 0.5),
        secondes=perf_counter() - tic,
    )
    return (
        frame.loc[cfg["calibration"] :, ["decision", "real", "mu"]],
        metrics,
        model,
        scaler,
        history,
    )


def optimize(name, data, cfg):
    if cfg["trials"] <= 1 or name in ["Naïf zéro", "Moyenne"]:
        return cfg, fit_model(name, data, cfg), []
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best = {}

    def objective(trial):
        params = cfg.copy()
        if trial.number:
            if name in RECURRENT + ["MLP"]:
                params["units"] = trial.suggest_categorical("units", [4, 8, 16, 32])
                params["layers"] = trial.suggest_int("layers", 1, 2)
            if name in RECURRENT:
                params["lr"] = trial.suggest_float("lr", 0.0003, 0.01, log=True)
                params["dropout"] = trial.suggest_float("dropout", 0, 0.35)
            if name in ["Random Forest", "XGBoost"]:
                params["depth"] = trial.suggest_int("depth", 2, 7)
                params["trees"] = trial.suggest_int("trees", 40, 200, step=20)
            if name in ["Ridge", "MLP"]:
                params["alpha"] = trial.suggest_float("alpha", 0.001, 100, log=True)
            if name == "Prophet":
                params["trend"] = trial.suggest_float("trend", 0.001, 0.3, log=True)
            if name in ["ARIMA", "SARIMA", "SARIMAX"]:
                params["order"] = [trial.suggest_int("p", 0, 2), 0, trial.suggest_int("q", 0, 2)]
        result = fit_model(name, data, params)
        loss = result[1]["MAE"]
        if loss < best.get("loss", np.inf):
            best.update(loss=loss, params=params, result=result)
        return loss

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=cfg["trials"])
    return (
        best["params"],
        best["result"],
        [{"essai": t.number + 1, "MAE": t.value, **t.params} for t in study.trials],
    )


def monthly_forecasts(name, data, params, result):
    """Rejouer chaque mois avec les hyperparamètres choisis avant la calibration."""
    frame, metrics, _, _, _ = result
    pieces = []
    for _, group in frame.groupby(frame.index.to_period("M")):
        start = group.index[0]
        # Réserver les 63 dernières séances connues à l’arrêt anticipé.
        known = data.index[data.index < start]
        if len(known) < 120:
            raise ValueError("Historique trop court pour une fenêtre mensuelle.")
        fold = dict(params, tune=str(known[-63].date()), calibration=str(start.date()))
        subset = data.loc[: group.index[-1]]
        predictions, _, model, scaler, history = fit_model(name, subset, fold)
        pieces.append(predictions)
    return pd.concat(pieces), metrics, model, scaler, history
