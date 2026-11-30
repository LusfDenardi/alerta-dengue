"""Treino e avaliação do modelo de previsão de dengue.

Protocolo (validação temporal, sem embaralhar):
  treino  : alvo em 2015–2022
  validação: alvo em 2023        -> escolha de hiperparâmetros
  teste   : alvo em 2024–2025    -> avaliação final (nunca vista no ajuste)
Depois da avaliação, o modelo de produção é re-treinado com todos os dados.

Uso:  python -m src.train
"""
from __future__ import annotations

import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZONS, MODELS_DIR, REPORTS_DIR, TRAIN_END, VAL_END
from .data import download_all
from .features import ALERT_LABELS, FEATURES, alert_level, build_dataset

SEED = 42
QUANTILES = (0.1, 0.9)

PARAM_GRID = {
    "learning_rate": [0.03, 0.08],
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [20, 80],
    "l2_regularization": [0.0, 1.0],
}


def hgb(loss="squared_error", quantile=None, **params):
    kw = dict(loss=loss, max_iter=600, early_stopping=True, validation_fraction=0.1,
              n_iter_no_change=30, random_state=SEED, **params)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def to_cases(y_log, pop):
    return np.expm1(np.clip(y_log, 0, None)) * pop / 1e5


def evaluate(df: pd.DataFrame, pred_log: np.ndarray) -> dict:
    pred_cases = to_cases(pred_log, df["pop"].values)
    pred_incid = np.expm1(np.clip(pred_log, 0, None))
    true_lvl = alert_level(df["target_incid"], df["target_chan_med"], df["target_chan_q3"])
    pred_lvl = alert_level(pred_incid, df["target_chan_med"], df["target_chan_q3"])
    epi_true, epi_pred = true_lvl == 2, pred_lvl == 2
    return {
        "mae_log": float(np.mean(np.abs(pred_log - df["target"].values))),
        "mae_cases": float(np.mean(np.abs(pred_cases - df["target_cases"].values))),
        "alert_acc": float(np.mean(true_lvl == pred_lvl)),
        "alert_f1_macro": float(f1_score(true_lvl, pred_lvl, average="macro")),
        "epidemia_recall": float(epi_pred[epi_true].mean()) if epi_true.any() else None,
        "epidemia_precision": float(epi_true[epi_pred].mean()) if epi_pred.any() else None,
    }


def split(data):
    tr = data[data["target_se"] <= TRAIN_END]
    va = data[(data["target_se"] > TRAIN_END) & (data["target_se"] <= VAL_END)]
    te = data[data["target_se"] > VAL_END]
    return tr, va, te


def tune(data: pd.DataFrame) -> dict:
    """Grid search na validação, escolhendo os melhores parâmetros de cada horizonte."""
    tr, va, _ = split(data)
    best = {h: (None, np.inf) for h in HORIZONS}
    keys = list(PARAM_GRID)
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        for h in HORIZONS:
            a, b = tr[tr["h"] == h], va[va["h"] == h]
            m = hgb(**params).fit(a[FEATURES], a["target"])
            score = float(np.mean(np.abs(m.predict(b[FEATURES]) - b["target"])))
            if score < best[h][1]:
                best[h] = (params, score)
        print(f"  {params} testado")
    for h, (p, s) in best.items():
        print(f"-> h={h}: {p} (MAE log val {s:.4f})")
    return {h: p for h, (p, _) in best.items()}


def main():
    t0 = time.time()
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    print("1) Carregando dados e construindo features...")
    raw = download_all()
    data = build_dataset(raw)
    tr, va, te = split(data)
    print(f"   linhas: treino={len(tr)}  val={len(va)}  teste={len(te)}")

    print("2) Ajuste de hiperparâmetros (validação = 2023)...")
    params = tune(data)

    print("3) Avaliação no teste (2024–2025), treinando em 2015–2023...")
    trva = pd.concat([tr, va])
    results, preds = {}, []
    for h in HORIZONS:
        a, b = trva[trva["h"] == h], te[te["h"] == h]
        model = hgb(**params[h]).fit(a[FEATURES], a["target"])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(a[FEATURES], a["target"])
        q_lo = hgb("quantile", QUANTILES[0], **params[h]).fit(a[FEATURES], a["target"])
        q_hi = hgb("quantile", QUANTILES[1], **params[h]).fit(a[FEATURES], a["target"])

        p_model = model.predict(b[FEATURES])
        lo, hi = q_lo.predict(b[FEATURES]), q_hi.predict(b[FEATURES])
        lo, hi = np.minimum(lo, p_model), np.maximum(hi, p_model)
        candidates = {
            "Persistência (repete última semana)": b["y_lag0"].values,
            "Sazonal ingênuo (mesma semana ano passado)": b["y_target_lastyear"].values,
            "Regressão Ridge": ridge.predict(b[FEATURES]),
            "Gradient Boosting (nosso modelo)": p_model,
        }
        results[h] = {name: evaluate(b, p) for name, p in candidates.items()}
        results[h]["Gradient Boosting (nosso modelo)"]["cobertura_intervalo_80"] = float(
            np.mean((b["target"].values >= lo) & (b["target"].values <= hi)))

        bb = b[["geocode", "city", "se", "target_se", "pop", "target_cases",
                "target_incid", "target_chan_med", "target_chan_q3"]].copy()
        bb["h"] = h
        bb["pred_cases"] = to_cases(p_model, b["pop"].values)
        bb["pred_lo"] = to_cases(lo, b["pop"].values)
        bb["pred_hi"] = to_cases(hi, b["pop"].values)
        bb["persist_cases"] = b["target_cases"].values * 0 + b["cases"].values
        preds.append(bb)

        print(f"\n   Horizonte {h} semana(s):")
        for name, m in results[h].items():
            print(f"     {name:<45} MAE casos={m['mae_cases']:8.1f}  "
                  f"MAE log={m['mae_log']:.3f}  F1 alerta={m['alert_f1_macro']:.3f}  "
                  f"recall epidemia={m['epidemia_recall']:.3f}")

        if h == 2:
            pred_incid = np.expm1(np.clip(p_model, 0, None))
            cm = confusion_matrix(
                alert_level(b["target_incid"], b["target_chan_med"], b["target_chan_q3"]),
                alert_level(pred_incid, b["target_chan_med"], b["target_chan_q3"]),
                labels=[0, 1, 2])
            results["confusion_h2"] = {"labels": ALERT_LABELS, "matrix": cm.tolist()}
            sample = b.sample(min(4000, len(b)), random_state=SEED)
            imp = permutation_importance(model, sample[FEATURES], sample["target"],
                                         n_repeats=5, random_state=SEED,
                                         scoring="neg_mean_absolute_error")
            results["feature_importance_h2"] = dict(sorted(
                zip(FEATURES, imp.importances_mean.round(5).tolist()),
                key=lambda kv: -kv[1]))

    pd.concat(preds).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    print("\n4) Treinando modelo de produção com todos os dados (2015–2025)...")
    prod = {}
    for h in HORIZONS:
        a = data[data["h"] == h]
        prod[h] = {
            "point": hgb(**params[h]).fit(a[FEATURES], a["target"]),
            "lo": hgb("quantile", QUANTILES[0], **params[h]).fit(a[FEATURES], a["target"]),
            "hi": hgb("quantile", QUANTILES[1], **params[h]).fit(a[FEATURES], a["target"]),
        }
    joblib.dump({"models": prod, "features": FEATURES, "params": {str(h): p for h, p in params.items()},
                 "horizons": HORIZONS, "trained_until": int(data["target_se"].max())},
                MODELS_DIR / "dengue_model.joblib", compress=3)

    meta = {"params": {str(h): p for h, p in params.items()}, "n_cities": int(data["geocode"].nunique()),
            "n_train_rows": len(trva), "n_test_rows": len(te),
            "results": {str(k): v for k, v in results.items()}}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nConcluído em {time.time() - t0:.0f}s. Modelo em models/, métricas em reports/.")


if __name__ == "__main__":
    main()
    try:
        from .lstm import run as run_lstm
    except ImportError:
        print("PyTorch não instalado — comparação com LSTM pulada "
              "(pip install -r requirements-train.txt).")
    else:
        run_lstm()
