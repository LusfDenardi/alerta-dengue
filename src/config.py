"""Configurações centrais do projeto Alerta Dengue."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

API_URL = "https://info.dengue.mat.br/api/alertcity"

YEAR_START = 2015
YEAR_END = 2025

# Horizonte de previsão (semanas à frente)
HORIZONS = [1, 2, 3, 4, 5, 6, 7, 8]

# Divisão temporal (por semana epidemiológica de referência)
TRAIN_END = 202252   # treino: 2015–2022
VAL_END = 202352     # validação: 2023 (ajuste de hiperparâmetros)
# teste: 2024–2025 (inclui a maior epidemia da história do Brasil, 2024)

# Municípios usados no treino (código IBGE de 7 dígitos -> nome esperado)
CITIES = {
    # Capitais
    1100205: "Porto Velho", 1200401: "Rio Branco", 1302603: "Manaus",
    1400100: "Boa Vista", 1501402: "Belém", 1600303: "Macapá",
    1721000: "Palmas", 2111300: "São Luís", 2211001: "Teresina",
    2304400: "Fortaleza", 2408102: "Natal", 2507507: "João Pessoa",
    2611606: "Recife", 2704302: "Maceió", 2800308: "Aracaju",
    2927408: "Salvador", 3106200: "Belo Horizonte", 3205309: "Vitória",
    3304557: "Rio de Janeiro", 3550308: "São Paulo", 4106902: "Curitiba",
    4205407: "Florianópolis", 4314902: "Porto Alegre", 5002704: "Campo Grande",
    5103403: "Cuiabá", 5208707: "Goiânia", 5300108: "Brasília",
    # Cidades grandes / médias do interior
    3509502: "Campinas", 3518800: "Guarulhos", 3543402: "Ribeirão Preto",
    3549805: "São José do Rio Preto", 3552205: "Sorocaba", 3548500: "Santos",
    3506003: "Bauru", 3541406: "Presidente Prudente", 3502804: "Araçatuba",
    3170206: "Uberlândia", 3118601: "Contagem", 3136702: "Juiz de Fora",
    3143302: "Montes Claros", 4113700: "Londrina", 4115200: "Maringá",
    4108304: "Foz do Iguaçu", 4104808: "Cascavel", 4209102: "Joinville",
    4305108: "Caxias do Sul", 2910800: "Feira de Santana",
    2504009: "Campina Grande", 2604106: "Caruaru", 2611101: "Petrolina",
    2307304: "Juazeiro do Norte", 5201108: "Anápolis",
    5201405: "Aparecida de Goiânia", 3303302: "Niterói",
    3301702: "Duque de Caxias", 3303500: "Nova Iguaçu",
    3301009: "Campos dos Goytacazes",
}
