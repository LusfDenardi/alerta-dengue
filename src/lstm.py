"""LSTM para comparação com o Gradient Boosting.

Entrada: sequência das últimas SEQ_LEN semanas (incidência log, clima, sazonalidade)
+ população. Saída: incidência log nas próximas 4 semanas (multi-output), prevista
como variação sobre a última semana observada (conexão residual).

Mesmo protocolo temporal do GB: early stopping na validação 2023, re-treino em
2015–2023 com o nº de épocas encontrado, avaliação nas mesmas linhas de 2024–2025.

Uso:  python -m src.lstm   (requer reports/ gerados por python -m src.train)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import HORIZONS, REPORTS_DIR, TRAIN_END, VAL_END
from .data import download_all
from .features import build_dataset, prepare_city

SEQ_LEN = 26
SEQ_COLS = ["y", "temp_min", "temp_med", "temp_max", "umid_med", "umid_min",
            "week_sin", "week_cos"]
H = len(HORIZONS)
SEEDS = [0, 1, 2]
NAME = "LSTM (rede neural)"


# ----------------------------------------------------------------------------- dados
def make_sequences(raw: pd.DataFrame):
    X, S, Ylast, Y, tse, meta = [], [], [], [], [], []
    for geocode, city_df in raw.groupby("geocode"):
        b = prepare_city(city_df)
        b["week_sin"] = np.sin(2 * np.pi * b["week"] / 52)
        b["week_cos"] = np.cos(2 * np.pi * b["week"] / 52)
        arr = b[SEQ_COLS].to_numpy(np.float32)
        y = b["y"].to_numpy(np.float32)
        se = b["se"].to_numpy()
        logpop = float(np.log(b["pop"].iloc[-1]))
        T = len(b)
        for t in range(SEQ_LEN - 1, T - 1):
            fut = np.full(H, np.nan, np.float32)
            fse = np.full(H, 999999)
            for i, h in enumerate(HORIZONS):
                if t + h < T:
                    fut[i], fse[i] = y[t + h], se[t + h]
            X.append(arr[t - SEQ_LEN + 1:t + 1])
            S.append([logpop])
            Ylast.append(y[t])
            Y.append(fut)
            tse.append(fse)
            meta.append((geocode, se[t]))
    meta = pd.DataFrame(meta, columns=["geocode", "se"])
    return (np.stack(X), np.array(S, np.float32), np.array(Ylast, np.float32),
            np.stack(Y), np.stack(tse), meta)


class Net(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden + 1, 64), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(64, H))

    def forward(self, x, s, ylast):
        out, _ = self.lstm(x)
        delta = self.head(torch.cat([out[:, -1], s], dim=1))
        return ylast.unsqueeze(1) + delta


def masked_l1(pred, y, mask):
    return (torch.abs(pred - y) * mask).sum() / mask.sum().clamp(min=1)


def fit(tensors, train_mask, val_mask=None, epochs=None, seed=0, max_epochs=100,
        patience=12, log=False):
    """Treina; com val_mask usa early stopping e devolve (modelo, melhor época)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, S, YL, Y = tensors
    model = Net(X.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    idx = torch.where(train_mask.any(1))[0]
    n_epochs = epochs or max_epochs
    best, best_ep, best_state, wait = np.inf, 0, None, 0
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = idx[torch.randperm(len(idx))]
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = masked_l1(model(X[b], S[b], YL[b]), Y[b], train_mask[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val_mask is not None:
            model.eval()
            with torch.no_grad():
                v = float(masked_l1(model(X, S, YL), Y, val_mask))
            if log:
                print(f"    época {ep:3d}  MAE(log) val = {v:.4f}")
            if v < best - 1e-4:
                best, best_ep, wait = v, ep, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best


def run():
    from .train import evaluate, split  # import tardio evita import circular

    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print("LSTM 1) Montando sequências...")
    raw = download_all()
    X, S, YL, Y, TSE, meta = make_sequences(raw)

    # normalização com estatísticas só do treino
    tr_rows = (TSE[:, 0] <= TRAIN_END)
    mu = X[tr_rows].reshape(-1, X.shape[2]).mean(0)
    sd = X[tr_rows].reshape(-1, X.shape[2]).std(0) + 1e-6
    Xn = (X - mu) / sd
    s_mu, s_sd = S[tr_rows].mean(0), S[tr_rows].std(0) + 1e-6
    Sn = (S - s_mu) / s_sd

    Yf = np.nan_to_num(Y)
    tens = tuple(torch.tensor(a) for a in (Xn, Sn, YL, Yf))
    valid = ~np.isnan(Y)
    m_train = torch.tensor(valid & (TSE <= TRAIN_END), dtype=torch.float32)
    m_val = torch.tensor(valid & (TSE > TRAIN_END) & (TSE <= VAL_END), dtype=torch.float32)
    m_trva = torch.tensor(valid & (TSE <= VAL_END), dtype=torch.float32)
    print(f"    {len(X)} sequências de {SEQ_LEN} semanas × {X.shape[2]} variáveis")

    print("LSTM 2) Early stopping na validação (2023)...")
    epochs = []
    for seed in SEEDS:
        _, ep, v = fit(tens, m_train, m_val, seed=seed)
        epochs.append(ep)
        print(f"    seed {seed}: melhor época {ep}, MAE(log) val = {v:.4f}")
    n_ep = int(np.median(epochs))

    print(f"LSTM 3) Re-treino em 2015–2023 por {n_ep} épocas (ensemble de {len(SEEDS)} seeds)...")
    preds = []
    for seed in SEEDS:
        model, _, _ = fit(tens, m_trva, epochs=n_ep, seed=seed)
        model.eval()
        with torch.no_grad():
            preds.append(model(*tens[:3]).numpy())
    P = np.mean(preds, axis=0)

    print("LSTM 4) Avaliação nas mesmas linhas de teste do Gradient Boosting...")
    data = build_dataset(raw)
    _, _, te = split(data)
    long = pd.concat([meta.assign(h=h, pred_lstm=P[:, i]) for i, h in enumerate(HORIZONS)])

    mpath = REPORTS_DIR / "metrics.json"
    metrics = json.loads(mpath.read_text())
    ppath = REPORTS_DIR / "test_predictions.csv"
    tp = pd.read_csv(ppath).drop(columns=["pred_lstm_cases"], errors="ignore")
    for h in HORIZONS:
        b = te[te["h"] == h].merge(long[long["h"] == h][["geocode", "se", "pred_lstm"]],
                                   on=["geocode", "se"], how="left")
        assert b["pred_lstm"].notna().all(), "LSTM sem previsão para alguma linha de teste"
        m = evaluate(b, b["pred_lstm"].to_numpy())
        metrics["results"][str(h)][NAME] = m
        print(f"    h={h}  MAE casos={m['mae_cases']:8.1f}  MAE log={m['mae_log']:.3f}  "
              f"F1 alerta={m['alert_f1_macro']:.3f}  recall epidemia={m['epidemia_recall']:.3f}")
    metrics["lstm"] = {"seq_len": SEQ_LEN, "hidden": 64, "layers": 2, "epochs": n_ep,
                       "seeds": SEEDS, "seq_features": SEQ_COLS}
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    lc = long.copy()
    tp = tp.merge(lc[["geocode", "se", "h", "pred_lstm"]], on=["geocode", "se", "h"], how="left")
    tp["pred_lstm_cases"] = np.expm1(np.clip(tp.pop("pred_lstm"), 0, None)) * tp["pop"] / 1e5
    tp.to_csv(ppath, index=False)
    print(f"LSTM concluída em {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    run()
