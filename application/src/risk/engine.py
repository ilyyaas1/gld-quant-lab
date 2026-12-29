import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2, norm, t

FAMILIES = ["GARCH", "GJR-GARCH", "EGARCH"]
LAWS = ["Student", "Normale"]


def diag(errors):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    lm, pvalue, *_ = het_arch(errors, nlags=12)
    lb = acorr_ljungbox(errors, lags=[12], return_df=True)
    return {
        "ARCH-LM": float(lm),
        "p ARCH": float(pvalue),
        "p Ljung-Box": float(lb.lb_pvalue.iloc[0]),
    }


def variance(frame, cfg, family, law, p, q):
    from arch import arch_model

    errors = (frame.real - frame.mu).iloc[:-1]
    n = int((errors.index < cfg["validation"]).sum())
    if n < 80 or (errors.index < cfg["test"]).sum() - n < 40:
        raise ValueError("Prévoir au moins 80 séances pour GARCH et 40 pour la validation.")
    spec = dict(
        mean="Zero",
        vol="EGARCH" if family == "EGARCH" else "GARCH",
        p=p,
        q=q,
        o=int(family != "GARCH"),
        dist="t" if law == "Student" else "normal",
        rescale=False,
    )
    fit = arch_model(errors.iloc[:n], **spec).fit(
        disp="off", show_warning=False, options={"maxiter": 600}
    )
    if fit.convergence_flag:
        raise ValueError("Ajustement sans convergence. Essayer un autre ordre.")
    params = fit.params.to_dict()
    # Prévision à un pas. En t, le dernier choc disponible est celui de t-1.
    history = list(fit.conditional_volatility.to_numpy() ** 2)
    shocks = errors.to_numpy()
    for i in range(n, len(frame)):
        h = params["omega"]
        if family == "EGARCH":
            z = [shocks[i - k] / np.sqrt(history[i - k]) for k in range(1, p + 1)]
            h += sum(
                params[f"alpha[{k}]"] * (abs(z[k - 1]) - np.sqrt(2 / np.pi))
                for k in range(1, p + 1)
            )
            h += params["gamma[1]"] * z[0]
            h += sum(params[f"beta[{k}]"] * np.log(history[i - k]) for k in range(1, q + 1))
            h = np.exp(h)
        else:
            h += sum(params[f"alpha[{k}]"] * shocks[i - k] ** 2 for k in range(1, p + 1))
            h += sum(params[f"beta[{k}]"] * history[i - k] for k in range(1, q + 1))
            if family == "GJR-GARCH":
                h += params["gamma[1]"] * min(0.0, shocks[i - 1]) ** 2
        if not np.isfinite(h) or h <= 0:
            raise ValueError("Variance invalide.")
        history.append(h)
    out = frame.iloc[n:].copy()
    out["sigma"] = np.sqrt(history[n:])
    return out, params


def measures(frame, nu, level):
    alpha = 1 - level / 100
    if nu:
        scale = np.sqrt((nu - 2) / nu)
        cutoff = t.ppf(1 - alpha, nu)
        quant = cutoff * scale
        tail = scale * t.pdf(cutoff, nu) * (nu + cutoff**2) / ((nu - 1) * alpha)
    else:
        quant = norm.ppf(1 - alpha)
        tail = norm.pdf(quant) / alpha
    out = frame.copy()
    out["VaR"] = quant * out.sigma - out.mu
    out["ES"] = tail * out.sigma - out.mu
    out["loss"] = -out.real
    out["breach"] = out.loss > out.VaR
    return out


def logprob(k, n, p):
    return xlogy(k, p) + xlogy(n - k, 1 - p)


def scores(df, level):
    sample = df.dropna(subset=["real"])
    n = len(sample)
    if not n:
        raise ValueError("Échantillon vide.")
    hit = sample.breach.to_numpy(dtype=int)
    count = int(hit.sum())
    alpha = 1 - level / 100
    lr = 2 * (logprob(count, n, count / n) - logprob(count, n, alpha))
    independent = logprob(hit[1:].sum(), n - 1, hit[1:].mean()) if n > 1 else 0.0
    conditional = 0.0
    for state in (0, 1):
        following = hit[1:][hit[:-1] == state]
        if len(following):
            conditional += logprob(following.sum(), len(following), following.mean())
    cc = lr + 2 * (conditional - independent)
    h = sample.sigma**2
    err = sample.real - sample.mu
    qlike = (np.log(h) + err**2 / h).mean()
    if (sample.ES <= 0).any():
        fz = np.inf
    else:
        fz = (
            hit * (sample.loss - sample.VaR) / (alpha * sample.ES)
            + sample.VaR / sample.ES
            + np.log(sample.ES)
            - 1
        ).mean()
    return {
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "QLIKE": float(qlike),
        "VaR–ES": float(fz),
        "Dépassements": count,
        "Taux (%)": 100 * count / n,
        "Kupiec": float(chi2.sf(max(lr, 0), 1)),
        "Christoffersen": float(chi2.sf(max(cc, 0), 2)),
    }


def rank(table):
    table = table.copy()
    table["Admis"] = (
        (table.Kupiec >= 0.05) & (table.Christoffersen >= 0.05) & np.isfinite(table["VaR–ES"])
    )
    return table.sort_values(["Admis", "VaR–ES", "QLIKE"], ascending=[False, True, True])
