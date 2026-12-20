"""Variáveis de formação dos grupos e sua preparação para os algoritmos.

Duas representações, nenhuma com preenchimento de valores ausentes:

- ``num``: variáveis numéricas com ``NaN`` onde não há o que medir, mais indicadores de ausência;
- ``cat``: variáveis que podem faltar viram categorias, com uma categoria própria para a ausência.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from juntaai.analise.clientes import CANDIDATAS

CONJUNTOS = {
    "V1": ["mrr", "linhas_vigentes", "tickets_por_contrato", "pct_tickets_admin",
           "sat_suporte", "sat_relacional"],
    "V2": ["mrr", "linhas_vigentes", "tempo_casa_anos", "assinou_12m", "tickets_por_contrato",
           "pct_tickets_admin", "variacao_tickets_6m", "pct_alta_prioridade",
           "sat_suporte", "sat_relacional"],
}
CONJUNTOS["V3"] = CONJUNTOS["V2"]  # mesmas variáveis, comportamento residualizado no porte
COMPORTAMENTO = ["tickets_por_contrato", "pct_tickets_admin", "variacao_tickets_6m",
                 "pct_alta_prioridade", "sat_suporte", "sat_relacional"]

# variável -> indicador de ausência correspondente
INDICADOR = {
    "mrr": "sem_mrr", "mrr_por_linha": "sem_mrr", "tickets_por_mil_mrr": "sem_mrr",
    "pct_tickets_admin": "sem_ticket", "variacao_tickets_6m": "sem_ticket",
    "pct_alta_prioridade": "sem_ticket", "pct_problema_incidente": "sem_ticket",
    "pct_tickets_abertos": "sem_ticket", "dias_ate_atualizacao": "sem_ticket",
    "tickets_recencia_dias": "sem_ticket", "sup_taxa_resposta": "sem_ticket",
    "sat_suporte": "sem_sup", "sup_nota_media": "sem_sup", "sup_pct_detrator": "sem_sup",
    "sat_relacional": "sem_rel", "rel_nota_media": "sem_rel", "rel_nota_ultima": "sem_rel",
    "rel_pct_detrator": "sem_rel", "rel_recencia_dias": "sem_rel",
    "propostas_recencia_dias": "sem_proposta", "propostas_valor_12m": "sem_proposta",
    "propostas_desconto_medio": "sem_proposta", "contratacoes_valor_12m": "sem_contratacao",
}


def contrair(media: pd.Series, n: pd.Series, m: float) -> pd.Series:
    """Média do cliente puxada para a média geral com peso n / (n + m)."""
    geral = (media * n).sum() / n[media.notna()].sum()
    return (n * media + m * geral) / (n + m)


def base(df: pd.DataFrame, m: float = 3) -> pd.DataFrame:
    """Acrescenta à tabela por cliente as variáveis derivadas usadas nos conjuntos."""
    b = df.copy()
    b["assinou_12m"] = (df.contratos_assinados_12m > 0).astype(float)
    b["sat_suporte"] = contrair(df.sup_nota_media, df.sup_respostas, m)
    b["sat_relacional"] = contrair(df.rel_nota_media, df.rel_respostas, m)
    b["sem_mrr"] = df.mrr.isna()
    b["sem_ticket"] = df.tickets_12m == 0
    b["sem_sup"] = df.sup_respostas == 0
    b["sem_rel"] = df.rel_respostas == 0
    b["sem_proposta"] = df.propostas_12m == 0
    b["sem_contratacao"] = df.contratacoes_valor_12m.isna()
    # tickets antigos não descrevem o perfil atual de quem não abriu nenhum em 12 meses
    for v, indicador in INDICADOR.items():
        if indicador == "sem_ticket" and v != "sup_taxa_resposta":
            b.loc[b.sem_ticket, v] = np.nan
    return b


def variaveis_amplas(b: pd.DataFrame) -> list[str]:
    """Candidatas filtradas em ordem, sem nenhum par com |Spearman| >= 0,8."""
    candidatas = [v for bloco in CANDIDATAS.values() for v in bloco]
    corr = b[candidatas].astype(float).corr(method="spearman", min_periods=100).abs()
    escolhidas = []
    for v in candidatas:
        if not (corr.loc[v, escolhidas] >= 0.8).any():
            escolhidas.append(v)
    return escolhidas


def variaveis_do(conjunto: str, b: pd.DataFrame) -> list[str]:
    return variaveis_amplas(b) if conjunto == "V4" else list(CONJUNTOS[conjunto])


def residualizar(b: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """Remove das colunas a parte linear explicada por contratos e MRR (só contratos para quem não tem MRR)."""
    b = b.copy()
    contratos, mrr = np.log1p(b.contratos_vigentes.astype(float)), np.log1p(b.mrr)
    for v in colunas:
        y = b[v].astype(float)
        if v == "tickets_por_contrato":
            y = np.log1p(y)
        residuo = pd.Series(np.nan, index=b.index)
        for grupo, preditores in ((b.mrr.notna(), [contratos, mrr]), (b.mrr.isna(), [contratos])):
            usar = grupo & y.notna()
            x = np.column_stack([np.ones(usar.sum())] + [p[usar] for p in preditores])
            residuo[usar] = y[usar] - x @ np.linalg.lstsq(x, y[usar], rcond=None)[0]
        b[v] = residuo
    return b


def transformar(s: pd.Series, escala: str, corte: bool) -> np.ndarray:
    """log1p em variáveis assimétricas, corte opcional no p99 e escala, calculados só no observado."""
    x = s.astype(float).copy()
    obs = x.notna()
    if x[obs].min() >= 0 and x[obs].max() > 1 and x[obs].skew() > 1:
        x = np.log1p(x)
    if corte:
        x = x.clip(upper=x.quantile(0.99))
    if x[obs].nunique() <= 2:
        return x.to_numpy()
    if escala == "quantil":
        escalador = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)
    else:
        escalador = RobustScaler()
    saida = np.full(len(x), np.nan)
    saida[obs] = escalador.fit_transform(x[obs].to_numpy().reshape(-1, 1)).ravel()
    return saida


def categorizar(v: str, s: pd.Series, residual: bool = False) -> pd.Series:
    """Categorias ordenadas, com 0 reservado à ausência. Resíduos são divididos em tercis."""
    obs = s.dropna()
    notas = v.startswith("sat_") and not residual
    if notas:
        faixas = [-np.inf, 7, 9, np.inf]  # baixa, média, alta
    elif v == "pct_tickets_admin" and not residual:
        faixas = [-np.inf, 1 / 3, 2 / 3, np.inf]  # produto, misto, administrativo
    elif v == "variacao_tickets_6m" and not residual:
        faixas = [-np.inf, -0.2, 0.2, np.inf]  # caiu, estável, cresceu
    else:
        cortes = np.unique(obs.quantile([1 / 3, 2 / 3]))
        faixas = [-np.inf, *cortes, np.inf]
    codigos = pd.cut(s, faixas, labels=False, right=not notas)
    return (codigos + 1).fillna(0).astype(int)


@dataclass
class Representacao:
    tipo: str
    x: np.ndarray            # matriz para os algoritmos (com NaN no tipo num)
    num: np.ndarray          # parte numérica
    cat: np.ndarray          # códigos inteiros: indicadores (num) ou categorias (cat)
    originais: pd.DataFrame  # variáveis em unidade original e indicadores, para interpretação
    variaveis: list[str]


def preparar(df: pd.DataFrame, conjunto="V2", tipo="num", escala="robusta", corte=False,
             pca=0.0, m=3, sem=()) -> Representacao:
    """Monta a representação de ``df``. ``sem`` remove variáveis (ablação)."""
    b = base(df, m)
    variaveis = [v for v in variaveis_do(conjunto, b) if v not in sem]
    original = b[variaveis].astype(float)
    indicadores = sorted({INDICADOR[v] for v in variaveis if v in INDICADOR})
    originais = pd.concat([original, b[indicadores].astype(float)], axis=1)
    if conjunto == "V3":
        b = residualizar(b, [v for v in COMPORTAMENTO if v in variaveis])

    if tipo == "num":
        num = np.column_stack([transformar(b[v], escala, corte) for v in variaveis])
        cat = b[indicadores].to_numpy(int)
        x = np.column_stack([num, cat.astype(float)])
    else:
        incompletas = [v for v in variaveis if b[v].isna().any()]
        completas = [v for v in variaveis if v not in incompletas]
        num = np.column_stack([transformar(b[v], escala, corte) for v in completas]) if completas \
            else np.empty((len(b), 0))
        cat = np.column_stack([categorizar(v, b[v], conjunto == "V3" and v in COMPORTAMENTO) for v in incompletas]) if incompletas \
            else np.empty((len(b), 0), dtype=int)
        colunas = [num] + [(cat[:, [j]] == np.unique(cat[:, j])).astype(float) for j in range(cat.shape[1])]
        x = np.column_stack(colunas)
        if pca:
            x = PCA(n_components=pca, random_state=0).fit_transform(x)
    return Representacao(tipo, x, num, cat, originais, variaveis)
