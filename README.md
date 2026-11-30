# 🦟 Alerta Dengue

Previsão de casos de dengue para as **próximas 4 semanas** por município brasileiro, com
**nível de alerta** baseado no canal endêmico (método da vigilância epidemiológica).
O modelo é treinado do zero com dados públicos, e o app Streamlit busca os dados ao vivo.

## Problema
Secretarias de saúde precisam de semanas de antecedência para abrir salas de hidratação,
remanejar equipes e intensificar o combate ao *Aedes aegypti*. A dengue é sazonal, mas a
magnitude de cada epidemia varia muito (2024 foi recorde histórico). O app responde à pergunta:
**"quantos casos teremos nas próximas semanas, e isso está acima do normal para a época?"**

## Estrutura
```
src/config.py     cidades de treino, anos, divisão temporal
src/data.py       coleta na API do InfoDengue (casos SINAN + clima)
src/features.py   limpeza, canal endêmico, features (lags, tendência, clima defasado, sazonalidade)
src/train.py      ajuste de hiperparâmetros, avaliação vs. baselines, modelo de produção
src/lstm.py       LSTM (PyTorch) para comparação, mesmo protocolo de validação
src/predict.py    inferência para um município
app.py            app Streamlit (previsão, desempenho do modelo, sobre)
data/raw/         cache dos dados baixados (1 CSV por município)
models/           modelo treinado (joblib)
reports/          métricas e previsões do período de teste
```

## Como rodar
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt   # app + PyTorch para a LSTM
python -m src.train        # baixa dados, treina GB e LSTM e avalia (~2 min)
streamlit run app.py
```

## Metodologia
- **Dados**: InfoDengue (Fiocruz/FGV) — 57 municípios (27 capitais + 30 cidades médias/grandes),
  2015–2025, semanal. Só dados brutos (casos notificados, população, temperatura, umidade);
  as estimativas/alertas do próprio InfoDengue **não** são usados.
- **Alvo**: `log(1 + incidência/100 mil)` na semana t+h, h = 1…8 (um modelo por horizonte).
- **Modelo**: `HistGradientBoostingRegressor` + regressão quantílica (10%/90%) para o intervalo.
- **Validação temporal**: treino 2015–2022 · validação 2023 (grid search) · **teste 2024–2025**.
- **Baselines**: persistência, sazonal ingênuo, regressão Ridge.
- **LSTM** (PyTorch, 2 camadas × 64): lê 26 semanas de incidência + clima + sazonalidade, prevê os 4 horizontes de uma vez, saída residual sobre a última semana, ensemble de 3 seeds.

## Resultados no teste (2024–2025)

| Horizonte | MAE casos: persistência | Ridge | Gradient Boosting | LSTM | MAE log: GB / LSTM | F1 alerta: GB / LSTM |
|---|---|---|---|---|---|---|
| 1 semana | 132,6 | 126,6 | 125,5 | **107,4** | **0,176** / 0,178 | **0,84** / 0,83 |
| 2 semanas | 230,8 | 192,2 | 185,6 | **172,5** | **0,236** / 0,245 | **0,805** / 0,801 |
| 4 semanas | 418,6 | 301,3 | 306,1 | **274,0** | **0,333** / 0,348 | **0,77** / 0,75 |
| 6 semanas | 598,2 | 403,9 | 393,6 | **363,2** | **0,421** / 0,434 | **0,72** / 0,70 |
| 8 semanas | 758,6 | 485,8 | 483,9 | **437,0** | **0,495** / 0,512 | **0,68** / 0,67 |

O modelo prevê até 8 semanas à frente porque os registros chegam com atraso: a última semana
completa fica umas 3–4 semanas antes de hoje, então os horizontes longos são o que permite
mostrar "esta semana" e as 3 seguintes no app. Os hiperparâmetros do Gradient Boosting são
escolhidos separadamente para cada horizonte.

A LSTM tem o menor erro em casos absolutos em todos os horizontes (vai melhor nas cidades grandes
e nos picos, que dominam essa métrica). O Gradient Boosting tem o menor erro relativo (escala log)
e o melhor F1 do alerta, que é o que o app entrega. Por isso ele segue como modelo do app.
O sazonal ingênuo é muito pior (MAE 985), porque 2024 não se parece com 2023.

## Limitações
- **Atraso de notificação**: as últimas semanas chegam incompletas; o app ignora as 2 últimas e parte da última semana completa.
- Sorotipos circulantes e vacinação não estão nos dados.
- O intervalo de 80% cobre 67–79% no teste, pior nos horizontes longos (dá para calibrar com conformal prediction).
