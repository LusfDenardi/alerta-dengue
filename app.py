"""Alerta Dengue — previsão de casos de dengue por município (Streamlit).

Rodar:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src.config import CITIES, RAW_DIR, REPORTS_DIR
from src.data import fetch_city
from src.features import ALERT_LABELS
from src.predict import forecast, load_model

st.set_page_config(page_title="Alerta Dengue", page_icon="🦟", layout="centered")

# ----------------------------------------------------------------------------- textos
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]

NIVEIS = {
    0: dict(nome="Dentro do normal", cor="#2e7d32", fundo="rgba(46,125,50,.12)", 
            frase="Os casos estão dentro do esperado para esta época do ano.",
            chamada="Bom momento para prevenir"),
    1: dict(nome="Acima do normal", cor="#d68a00", fundo="rgba(230,161,0,.14)", 
            frase="Os casos estão acima do esperado para esta época do ano.",
            chamada="Fique atento"),
    2: dict(nome="Epidemia", cor="#c62828", fundo="rgba(198,40,40,.12)", 
            frase="Os casos estão muito acima do esperado para a época: situação de epidemia.",
            chamada="Redobre os cuidados"),
}
SEM_NIVEL = dict(nome="Sem comparação", cor="#616161", fundo="rgba(127,127,127,.12)", 
                 frase="Não há histórico suficiente para comparar com anos anteriores.",
                 chamada="Previna-se")

PREVENCAO = [
    "**Elimine água parada**: pratinhos de vaso, pneus, garrafas, baldes, calhas e lajes.",
    "**Tampe** caixas d'água, tonéis e cisternas.",
    "**Esfregue** com bucha os potes de água de animais e vasos: os ovos do mosquito grudam na parede.",
    "**Use repelente** e, se puder, telas nas janelas.",
    "Reserve **10 minutos por semana** para vistoriar a casa e o quintal.",
]
SINTOMAS = [
    "Febre alta que começa de repente",
    "Dor de cabeça e **dor atrás dos olhos**",
    "Dores no corpo e nas articulações",
    "Manchas vermelhas na pele, cansaço",
]
ALARME = ("Dor forte na barriga, vômitos que não param, sangramento no nariz ou na gengiva, "
          "tontura ou desmaio, sonolência ou irritação fora do normal.")
GESTORES = {
    0: ["Momento ideal para ações preventivas antes da alta temporada.",
        "Manter rotina de eliminação de criadouros e visitas de agentes de endemias."],
    1: ["Intensificar mutirões de limpeza e visitas domiciliares.",
        "Comunicar a população; reforçar estoque de soro e hidratação nas UBS.",
        "Preparar o fluxo de atendimento para casos suspeitos."],
    2: ["Ativar o plano de contingência: salas de hidratação e ampliação de leitos.",
        "Bloqueio de transmissão nas áreas com mais casos.",
        "Ampliar horário de atendimento das unidades de saúde."],
}


# Semanas mais recentes ignoradas pelo modelo: os registros de dengue chegam ao sistema com
# atraso, então essas semanas ainda aparecem com bem menos casos do que realmente tiveram.
SEMANAS_INCOMPLETAS = 2
# Abaixo disso não faz sentido falar em "acima do normal": em cidades muito pequenas uma fração
# de caso já vira uma incidência alta por 100 mil habitantes.
MIN_CASOS_ALERTA = 5

# ----------------------------------------------------------------------------- helpers
def fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def aprox(n: float) -> str:
    """Arredonda para 2 algarismos significativos (o modelo não tem precisão de unidade)."""
    n = float(n)
    if n < 100:
        return fmt(round(n))
    mag = 10 ** (int(np.floor(np.log10(n))) - 1)
    return fmt(round(n / mag) * mag)


def casos_txt(n: float) -> str:
    """Texto do número de casos para frases: 'cerca de 1.600 casos', 'menos de 1 caso'."""
    if n < 1:
        return "menos de 1 caso"
    a = aprox(n)
    return f"cerca de {a} caso" + ("" if a == "1" else "s")


def semana_br(d) -> str:
    d = pd.Timestamp(d)
    fim = d + pd.Timedelta(days=6)
    if d.month == fim.month:
        return f"{d.day} a {fim.day} de {MESES[fim.month - 1]}"
    return f"{d.day} {MESES[d.month - 1]} a {fim.day} {MESES[fim.month - 1]}"


def inicio_semana(d: date) -> pd.Timestamp:
    """Semanas epidemiológicas começam no domingo."""
    return pd.Timestamp(d - timedelta(days=(d.weekday() + 1) % 7))


def rotulo_semana(n: int) -> str:
    return {0: "Esta semana", 1: "Próxima semana"}.get(n, f"Daqui a {n} semanas")


def dot(cor: str) -> str:
    return (f'<span style="display:inline-block;width:.65em;height:.65em;border-radius:50%;'
            f'background:{cor};margin-right:.4em;vertical-align:middle"></span>')


CFG_GRAF = {"displaylogo": False, "locale": "pt-BR",
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"]}


def nivel(v):
    return NIVEIS.get(v, SEM_NIVEL) if v is not None and not pd.isna(v) else SEM_NIVEL


# ----------------------------------------------------------------------------- dados
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def municipios_ibge() -> pd.DataFrame:
    try:
        r = requests.get("https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
                         "?view=nivelado", timeout=30)
        r.raise_for_status()
        df = pd.DataFrame(r.json())[["municipio-id", "municipio-nome", "UF-sigla"]]
        df.columns = ["geocode", "nome", "uf"]
    except Exception:  # noqa: BLE001  fallback: só as cidades de treino
        df = pd.DataFrame({"geocode": list(CITIES), "nome": list(CITIES.values()), "uf": ""})
    df["label"] = df["nome"] + np.where(df["uf"] != "", " (" + df["uf"] + ")", "")
    return df.sort_values("label").reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def carregar_serie(geocode: int, nome: str) -> tuple[pd.DataFrame, bool]:
    """Busca a série ao vivo no InfoDengue; se falhar, usa o cache local. -> (dados, ao_vivo)"""
    try:
        df = fetch_city(geocode, 2015, date.today().year)
        if df.empty:
            raise ValueError("sem dados")
        df["city"] = nome
        return df, True
    except Exception:  # noqa: BLE001
        path = RAW_DIR / f"{geocode}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            df["city"] = nome
            return df, False
        raise


@st.cache_data(show_spinner=False)
def carregar_relatorios():
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
    return metrics, preds


# ----------------------------------------------------------------------------- gráfico
def grafico(hist, raw, fc, drop_last, pop, hoje, semanas=26):
    k = pop / 1e5
    h = hist.tail(semanas)
    ult = h.iloc[-1]
    datas = pd.concat([h["date"], fc["date"]])
    med = pd.concat([h["chan_med"], fc["chan_med"]]) * k
    q3 = pd.concat([h["chan_q3"], fc["chan_q3"]]) * k
    hover = "%{y:,.0f} casos<extra></extra>"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=datas, y=med, fill="tozeroy", fillcolor="rgba(46,125,50,.13)",
                             line=dict(width=0), name="Normal para a época", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=datas, y=q3, line=dict(color="#c62828", dash="dot", width=1.5),
                             name="Nível de epidemia", hovertemplate="nível de epidemia: " + hover))
    fig.add_trace(go.Scatter(x=h["date"], y=h["cases"], line=dict(color="#1565c0", width=3),
                             name="Casos registrados", hovertemplate=hover))
    if drop_last:
        inc = raw.sort_values("se").tail(drop_last)
        fig.add_trace(go.Scatter(x=inc["date"], y=inc["cases"], mode="markers",
                                 marker=dict(color="#9e9e9e", symbol="circle-open", size=9,
                                             line=dict(width=2)),
                                 name="Registros ainda chegando",
                                 hovertemplate="%{y:,.0f} casos (incompleto)<extra></extra>"))
    fx_d = [ult["date"], *fc["date"]]
    fig.add_trace(go.Scatter(x=fx_d + fx_d[::-1],
                             y=[ult["cases"], *fc["cases_hi"]] + [*fc["cases_lo"], ult["cases"]][::-1],
                             fill="toself", fillcolor="rgba(106,27,154,.15)", line=dict(width=0),
                             mode="lines", name="Margem de incerteza", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx_d, y=[ult["cases"], *fc["cases"]], mode="lines",
                             line=dict(color="#6a1b9a", width=3, dash="dash"),
                             name="Previsão", hovertemplate="previsão: " + hover))
    fig.add_shape(type="line", x0=hoje, x1=hoje, y0=0, y1=1, yref="paper",
                  line=dict(color="rgba(127,127,127,.7)", width=1, dash="dash"))
    fig.add_annotation(x=hoje, y=1, yref="paper", text="hoje", showarrow=False,
                       yanchor="bottom", font=dict(size=12))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=24, b=0), separators=",.",
                      dragmode="zoom",
                      hovermode="x unified", yaxis_title="casos por semana",
                      xaxis=dict(tickformat="%d/%m", hoverformat="semana de %d/%m/%Y"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    return fig


# ============================================================================ CABEÇALHO
st.title("Alerta Dengue")
st.markdown("Veja como a dengue deve evoluir na sua cidade nas próximas semanas e o que fazer.")

tab_cidade, tab_confianca, tab_como = st.tabs(
    ["Minha cidade", "Dá para confiar?", "Como funciona"])


# ============================================================================ MINHA CIDADE
def aba_cidade():
    mun = municipios_ibge()
    por_geo = dict(zip(mun["geocode"], mun["label"]))

    # cidade vinda do link compartilhado (?cidade=código IBGE)
    qp = st.query_params.get("cidade")
    if "cidade" not in st.session_state and qp and qp.isdigit() and int(qp) in por_geo:
        st.session_state["cidade"] = por_geo[int(qp)]

    kw = {} if "cidade" in st.session_state else {"index": None}
    escolha = st.selectbox("Qual é a sua cidade?", mun["label"], key="cidade",
                           placeholder="Digite o nome da sua cidade…", **kw)

    if escolha is None:
        st.query_params.clear()
        st.write("Experimente:")
        cols = st.columns(4)
        for col, geo in zip(cols, [3550308, 3304557, 3106200, 5300108]):
            if geo in por_geo:
                col.button(por_geo[geo], width="stretch",
                           on_click=lambda g=geo: st.session_state.update(cidade=por_geo[g]))
        st.markdown(
            "#### Como usar\n"
            "1. **Escolha sua cidade** na caixa acima (funciona para qualquer município do Brasil).\n"
            "2. Veja se a dengue está **dentro do normal, acima do normal ou em epidemia**.\n"
            "3. Confira a **previsão das próximas semanas** e as dicas de prevenção.")
        return

    row = mun[mun["label"] == escolha].iloc[0]
    geocode, nome = int(row["geocode"]), str(row["nome"])
    st.query_params["cidade"] = str(geocode)

    drop_last = SEMANAS_INCOMPLETAS

    with st.spinner(f"Buscando os dados de {nome}…"):
        try:
            raw, ao_vivo = carregar_serie(geocode, nome)
        except Exception:  # noqa: BLE001
            st.error(f"Não conseguimos obter os dados de {nome} agora. Tente novamente em "
                     "alguns minutos.")
            return

    if len(raw) < 160:
        st.warning(f"{nome} ainda não tem histórico suficiente (pelo menos 3 anos de registros) "
                   "para uma previsão confiável.")
        return

    hist, fc = forecast(raw, drop_last=drop_last)
    fc.loc[fc["cases"] < MIN_CASOS_ALERTA, "level"] = 0
    pop = float(hist["pop"].iloc[-1])
    ult = hist.iloc[-1]
    hoje = date.today()
    sem_atual = inicio_semana(hoje)
    fc["n"] = ((fc["date"] - sem_atual).dt.days // 7).astype(int)
    proximas = fc[fc["n"] >= 0].head(4)
    if proximas.empty:
        st.warning("Os dados disponíveis para esta cidade estão desatualizados; mostrando a "
                   "previsão mais recente possível.")
        proximas = fc.tail(4).assign(n=lambda d: d["n"].clip(lower=0))

    agora = proximas.iloc[0]
    niveis_validos = [int(v) for v in proximas["level"] if v is not None and not pd.isna(v)]
    pior = max(niveis_validos) if niveis_validos else None
    nv = nivel(agora["level"])          # o destaque mostra a situação desta semana

    # aviso se a previsão piorar nas semanas seguintes
    piora = ""
    if pior is not None and not pd.isna(agora["level"]) and pior > int(agora["level"]):
        quando = proximas[proximas["level"] == pior].iloc[0]
        np_ = NIVEIS[pior]
        piora = (f'<div style="margin-top:10px;font-weight:600">{dot(np_["cor"])}A previsão indica '
                 f'<span style="color:{np_["cor"]}">{np_["nome"].lower()}</span> '
                 f'{rotulo_semana(int(quando["n"])).lower()} ({semana_br(quando["date"])}).</div>')

    # comparação com o normal e tendência
    ratio = agora["incid"] / max(agora["chan_med"], 0.5) if not pd.isna(agora["chan_med"]) else None
    if ratio is None:
        comp = ""
    elif agora["level"] == 0 or ratio < 1.1:
        comp = ", dentro do normal para a época"
    elif ratio >= 2:
        comp = f", cerca de {ratio:.1f} vezes o normal para a época".replace(".", ",")
    else:
        comp = f", {ratio - 1:.0%} acima do normal para a época"
    var = proximas["cases"].iloc[-1] / max(agora["cases"], 1)
    if var > 1.15:
        tend = "de **alta**"
    elif var < 0.87:
        tend = "de **queda**"
    else:
        tend = "de **estabilidade**"

    # ---- destaque principal
    st.markdown(
        f"""<div style="background:{nv['fundo']};border-left:8px solid {nv['cor']};
        border-radius:12px;padding:18px 22px;margin:6px 0 4px">
        <div style="font-size:.95rem;opacity:.8">Dengue em <b>{nome}</b> {rotulo_semana(int(agora['n'])).lower()}</div>
        <div style="font-size:2.1rem;font-weight:800;color:{nv['cor']};line-height:1.25">
        {dot(nv['cor'])}{nv['nome']}</div>
        <div style="margin-top:4px">{nv['frase']}</div>{piora}</div>""",
        unsafe_allow_html=True)
    st.markdown(f"Estimamos **{casos_txt(agora['cases'])} {rotulo_semana(int(agora['n'])).lower()}**"
                f"{comp}. A tendência é {tend} nas semanas seguintes.")

    if pop < 100_000:
        st.caption("Em cidades pequenas, poucos casos já mudam bastante o cenário, então a "
                   "previsão tende a ser menos precisa.")

    # ---- semana a semana
    st.markdown("#### Semana a semana")
    cols = st.columns(len(proximas))
    for col, (_, r) in zip(cols, proximas.iterrows()):
        n = nivel(r["level"])
        with col.container(border=True):
            st.markdown(
                f"""<div style="font-weight:700">{rotulo_semana(int(r['n']))}</div>
                <div style="font-size:.8rem;opacity:.65">{semana_br(r['date'])}</div>
                <div style="font-size:1.7rem;font-weight:800;margin-top:6px">{'&lt;1' if r['cases'] < 1 else '~' + aprox(r['cases'])}</div>
                <div style="font-size:.8rem;opacity:.7">casos previstos<br>de {aprox(r['cases_lo'])}
                a {aprox(r['cases_hi'])}</div>
                <div style="margin-top:6px;color:{n['cor']};font-weight:700;font-size:.9rem">
                {dot(n['cor'])}{n['nome']}</div>""",
                unsafe_allow_html=True)

    # ---- gráfico
    st.markdown("#### Últimos meses e previsão")
    periodo = st.segmented_control("Mostrar", ["3 meses", "6 meses", "1 ano", "2 anos"],
                                   default="3 meses", key="periodo")
    semanas = {"3 meses": 13, "6 meses": 26, "1 ano": 52, "2 anos": 104}[periodo or "3 meses"]
    st.plotly_chart(grafico(hist, raw, fc, drop_last, pop, pd.Timestamp(hoje), semanas),
                    width="stretch", config=CFG_GRAF)
    st.caption("Linha azul: casos já registrados. Tracejado roxo: previsão, com a margem de "
               "incerteza em roxo claro. Área verde: o que é normal para a época. Linha vermelha "
               "pontilhada: acima dela, a cidade está em epidemia. Círculos cinza: semanas "
               "cujos registros ainda estão chegando ao sistema, por isso o modelo parte da "
               "última semana completa. Para dar zoom, arraste sobre o trecho que quer ver; "
               "clique duas vezes para voltar.")

    # ---- o que fazer
    st.markdown(f"#### {nivel(pior)['chamada']}: o que você pode fazer")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Proteja sua casa**")
        st.markdown("\n".join(f"- {p}" for p in PREVENCAO))
    with c2:
        st.markdown("**Sintomas da dengue**")
        st.markdown("\n".join(f"- {s}" for s in SINTOMAS))
        st.markdown("Com sintomas, **beba bastante água** e procure uma unidade de saúde. "
                    "Não tome AAS/aspirina nem anti-inflamatórios sem orientação médica.")
    st.error(f"**Procure atendimento imediatamente se tiver:** {ALARME}")

    if pior is not None:
        with st.expander("Para gestores e profissionais de saúde"):
            st.markdown("\n".join(f"- {a}" for a in GESTORES[pior]))
            incid_txt = f"{agora['incid']:.1f}".replace(".", ",")
            st.caption(f"População: {fmt(pop)} · incidência prevista para {rotulo_semana(int(agora['n'])).lower()}: "
                       f"{incid_txt} casos por 100 mil hab. · "
                       "nível calculado pelo canal endêmico (mediana e 3º quartil dos 5 anos "
                       "anteriores).")

    st.caption(f"Dados: InfoDengue (Fiocruz/FGV){'' if ao_vivo else ' — cópia local, a fonte não respondeu'}. "
               f"Último registro considerado: semana de {semana_br(ult['date'])} de "
               f"{pd.Timestamp(ult['date']).year}. Previsão feita por um modelo de inteligência "
               "artificial; não substitui as orientações da Secretaria de Saúde.")


with tab_cidade:
    aba_cidade()


# ============================================================================ DÁ PARA CONFIAR?
def aba_confianca():
    metrics, preds = carregar_relatorios()
    res = metrics["results"]
    hs = sorted(int(h) for h in res if h.isdigit())
    gb = "Gradient Boosting (nosso modelo)"

    st.markdown(
        "Para saber se dá para confiar no modelo, fizemos um teste honesto: ele aprendeu com "
        "dados de **2015 a 2023** e depois tentou prever **2024 e 2025** sem ver o que "
        "aconteceu. Esse período inclui a **maior epidemia de dengue da história do Brasil**.")
    st.markdown(
        "Os números e o gráfico desta página vêm desse **modelo de teste**. Depois de aprovado, o "
        "modelo foi treinado de novo com todos os dados até 2025, e é essa versão que faz as "
        "previsões atuais da aba *Minha cidade*. Ela nunca é usada para \"prever\" 2024 ou 2025, "
        "porque já conhece esses anos e o resultado não valeria como teste.")

    h = st.select_slider("Previsão feita com quantas semanas de antecedência?", options=hs,
                         value=4 if 4 in hs else hs[0],
                         format_func=lambda v: f"{v} semana{'s' if v > 1 else ''}")
    m = res[str(h)][gb]
    d = preds[(preds["h"] == h) & (preds["target_cases"] >= 20)]
    erro_tipico = float(np.median(np.abs(d["pred_cases"] - d["target_cases"]) / d["target_cases"]))

    c1, c2, c3 = st.columns(3)
    c1.metric("Epidemias avisadas", f"{m['epidemia_recall'] * 10:.0f} em 10".replace(".", ","),
              help="Das semanas em que houve epidemia, em quantas o modelo tinha avisado "
                   "com essa antecedência.", border=True)
    c2.metric("Alarmes que se confirmaram", f"{m['epidemia_precision'] * 10:.0f} em 10",
              help="Quando o modelo previu epidemia, em quantas vezes ela realmente aconteceu.",
              border=True)
    c3.metric("Erro típico", f"{erro_tipico:.0%}",
              help="Em metade das semanas, a diferença entre o número previsto e o real de casos "
                   "foi menor que isso.", border=True)
    st.caption("Quanto mais longe no futuro, mais difícil prever. Mude a antecedência acima "
               "para comparar.")

    st.markdown("#### Veja na prática")
    cidades = sorted(preds["city"].unique())
    cidade = st.selectbox("Cidade", cidades, index=cidades.index("Rio de Janeiro"))
    dd = preds[(preds["city"] == cidade) & (preds["h"] == h)].sort_values("target_se").copy()
    dd["data"] = pd.to_datetime(dd["target_se"].astype(int).astype(str) + "0", format="%Y%U%w",
                                errors="coerce")
    dd = dd.dropna(subset=["data"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd["data"], y=dd["target_cases"], name="O que aconteceu",
                             line=dict(color="#1565c0", width=3),
                             hovertemplate="%{y:,.0f} casos<extra></extra>"))
    fig.add_trace(go.Scatter(x=dd["data"], y=dd["pred_cases"],
                             name=f"O que o modelo previu {h} semana{'s' if h > 1 else ''} antes",
                             line=dict(color="#6a1b9a", width=2.5, dash="dash"),
                             hovertemplate="%{y:,.0f} casos<extra></extra>"))
    fig.update_layout(height=360, separators=",.", hovermode="x unified",
                      yaxis_title="casos por semana",
                      xaxis=dict(tickformat="%m/%Y", hoverformat="%d/%m/%Y"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
                      margin=dict(l=0, r=0, t=10, b=0), dragmode="zoom")
    st.plotly_chart(fig, width="stretch", config=CFG_GRAF)
    st.caption("Arraste sobre o gráfico para dar zoom; clique duas vezes para voltar.")

    with st.expander("Detalhes técnicos (métricas, comparação de modelos)"):
        st.markdown(
            "Protocolo de validação temporal: treino 2015–2022, validação 2023 (escolha de "
            "hiperparâmetros), teste 2024–2025. "
            f"{metrics['n_cities']} municípios, {fmt(metrics['n_test_rows'])} previsões de teste. "
            "MAE = erro absoluto médio; F1 macro do alerta = acerto nos 3 níveis.")
        rows = []
        for name, mm in res[str(h)].items():
            rows.append({"Modelo": name, "MAE (casos)": mm["mae_cases"],
                         "MAE (log incid.)": mm["mae_log"],
                         "F1 macro do alerta": mm["alert_f1_macro"],
                         "Recall 'Epidemia'": mm["epidemia_recall"],
                         "Precisão 'Epidemia'": mm["epidemia_precision"]})
        st.dataframe(pd.DataFrame(rows).style.format(precision=3)
                     .format({"MAE (casos)": "{:.1f}"})
                     .highlight_min(subset=["MAE (casos)", "MAE (log incid.)"], color="#c8e6c9")
                     .highlight_max(subset=["F1 macro do alerta"], color="#c8e6c9"),
                     hide_index=True, width="stretch")

        p = "Persistência (repete última semana)"
        lstm = "LSTM (rede neural)"
        x = [f"{v} sem" for v in hs]
        fig = go.Figure()
        for nome_m, cor in [(gb, "#6a1b9a"), (lstm, "#ef6c00")]:
            if nome_m in res[str(hs[0])]:
                fig.add_trace(go.Bar(x=x, name=nome_m.split(" (")[0], marker_color=cor,
                                     y=[100 * (1 - res[str(v)][nome_m]["mae_cases"]
                                               / res[str(v)][p]["mae_cases"]) for v in hs]))
        fig.update_layout(title="Redução do erro em casos vs. repetir a última semana (%)",
                          height=320, barmode="group", margin=dict(l=0, r=0, t=40, b=0),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        cobert = [res[str(v)][gb].get("cobertura_intervalo_80", np.nan) * 100 for v in hs]
        fig = go.Figure(go.Bar(x=x, y=cobert, marker_color="#1565c0",
                               text=[f"{c:.0f}%" for c in cobert]))
        fig.add_hline(y=80, line_dash="dot", annotation_text="ideal: 80%")
        fig.update_layout(title="Cobertura real da margem de incerteza (intervalo de 80%)",
                          yaxis_range=[0, 100], height=300, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        c1, c2 = st.columns(2)
        with c1:
            cm = np.array(res["confusion_h2"]["matrix"])
            cmn = cm / cm.sum(axis=1, keepdims=True)
            fig = go.Figure(go.Heatmap(z=cmn, x=ALERT_LABELS, y=ALERT_LABELS,
                                       colorscale="Purples", text=cm,
                                       texttemplate="%{text}<br>(%{z:.0%})", showscale=False))
            fig.update_layout(title="Matriz de confusão (2 semanas)", xaxis_title="Previsto",
                              yaxis_title="Real", yaxis_autorange="reversed", height=340,
                              margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with c2:
            imp = pd.Series(res["feature_importance_h2"]).head(10)[::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                                   marker_color="#2e7d32"))
            fig.update_layout(title="Importância das variáveis (2 sem.)", xaxis_type="log",
                              height=340, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


with tab_confianca:
    aba_confianca()


# ============================================================================ COMO FUNCIONA
with tab_como:
    st.markdown(f"""
#### Em 3 passos
**1. Coletamos os dados.** Toda semana, os casos de dengue notificados no Brasil e o clima
(temperatura e umidade) de cada cidade são reunidos pelo projeto InfoDengue, da Fiocruz e da FGV.

**2. Um modelo de inteligência artificial faz a previsão.** Ele aprendeu com 10 anos de dados
de 57 cidades como a dengue costuma evoluir: o ritmo de crescimento dos casos, a época do ano
e o efeito do calor e da umidade, que favorecem o mosquito algumas semanas depois.

**3. Comparamos com o normal da sua cidade.** A previsão é comparada com o que aconteceu na
mesma época nos últimos 5 anos. É o mesmo método usado pela vigilância em saúde:

- {dot(NIVEIS[0]['cor'])}**Dentro do normal**: até o valor típico para a época.
- {dot(NIVEIS[1]['cor'])}**Acima do normal**: mais casos que o típico, mas ainda não epidemia.
- {dot(NIVEIS[2]['cor'])}**Epidemia**: mais casos do que em 3 de cada 4 anos anteriores na mesma época.

#### Por que a semana atual é uma estimativa?
Um caso de dengue leva algumas semanas entre a consulta e o registro no sistema. Por isso os
números oficiais das últimas semanas sempre parecem baixos e depois sobem. O modelo usa só as
semanas já completas e **estima** como está a situação agora e nas próximas semanas.

#### Limitações
- Previsões têm incerteza: por isso mostramos uma **margem** além do número principal.
- O modelo não sabe de mudanças no tipo de vírus em circulação nem do efeito da vacinação.
- Em cidades pequenas, poucos casos mudam muito o cenário, e a previsão é menos precisa.
- É um projeto acadêmico e **não substitui** os boletins oficiais da Secretaria de Saúde.
""", unsafe_allow_html=True)
    with st.expander("Detalhes técnicos"):
        bundle = load_model()
        st.markdown(f"""
- **Dados**: API do InfoDengue — casos notificados (SINAN), população, temperatura e umidade
  semanais de 57 municípios (27 capitais + 30 cidades médias/grandes), 2015–2025. As estimativas,
  Rt e alertas calculados pelo próprio InfoDengue **não** são usados: o modelo é treinado do zero.
- **Alvo**: `log(1 + incidência por 100 mil hab.)` em t+h, h = 1…{max(bundle['horizons'])} semanas
  (um modelo por horizonte). Horizontes longos cobrem o atraso de notificação.
- **Modelo do app**: `HistGradientBoostingRegressor`, com hiperparâmetros escolhidos para cada
  horizonte por grid search na validação de 2023; margem de incerteza por regressão quantílica (10% e 90%).
- **Comparação**: persistência, sazonal ingênuo, Ridge e uma **LSTM** (PyTorch, 2 camadas × 64,
  26 semanas de entrada, ensemble de 3 seeds). A LSTM erra menos em casos absolutos (vai melhor em
  cidades grandes e picos); o Gradient Boosting erra menos na escala relativa e acerta mais o
  nível de alerta, que é o que o app entrega.
- **Features**: defasagens e médias móveis da incidência, tendência, carga acumulada em 26/52
  semanas, clima com defasagem de 4–8 semanas, sazonalidade da semana-alvo e mesma época em
  anos anteriores.
- **Nível de alerta**: canal endêmico, com mediana e 3º quartil da mesma semana epidemiológica
  nos 5 anos anteriores (piso de 0,5 e 1 caso/100 mil).
""")
