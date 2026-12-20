"""Testa se os perfis diferem em variáveis que não entraram na formação deles.

Variáveis usadas no agrupamento diferem entre os grupos por construção, então não são testadas. Para as demais:

- numéricas: Kruskal-Wallis, com tamanho de efeito épsilon², entre 0 e 1, seguido de Mann-Whitney em cada par de
  perfis, com correção de Bonferroni pelo número de pares e delta de Cliff, entre -1 e 1;
- sim/não e categóricas: qui-quadrado, com tamanho de efeito V de Cramér, entre 0 e 1.

Os valores-p da comparação geral recebem a correção de Holm. Com milhares de clientes, diferenças mínimas já são
significativas, e é o tamanho do efeito que diz se importam. Como referência, o mesmo efeito é calculado para grupos
formados só pelo porte (número de contratos vigentes).
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

NUMERICAS = {
    "MRR": "mrr", "Valor dos contratos vigentes": "valor_contratos_vigentes",
    "Contratações em 12 meses": "contratacoes_valor_12m", "Contratos vigentes": "contratos_vigentes",
    "Produtos distintos": "produtos_vigentes", "Tickets em 12 meses": "tickets_12m",
    "Tickets por contrato": "tickets_por_contrato", "Nota de suporte": "sup_nota_media",
    "Nota relacional": "rel_nota_media",
}
CATEGORICAS = {
    "Teve cancelamento": lambda df: df.algum_cancelamento,
    "Abriu ticket": lambda df: df.tickets_12m > 0,
    "Respondeu pesquisa de suporte": lambda df: df.sup_respostas > 0,
    "Respondeu pesquisa relacional": lambda df: df.rel_respostas > 0,
    "Segmento": lambda df: df.segmento,
    "UF": lambda df: df.uf,
}
N_CATEGORIAS = 10  # as categorias menos frequentes são somadas em "outras"


def numerica(valores: pd.Series, grupos: pd.Series) -> tuple[float, float]:
    """(valor-p, épsilon²) entre os clientes com valor."""
    presentes = valores.notna()
    amostras = [v.to_numpy() for _, v in valores[presentes].astype(float).groupby(grupos[presentes])]
    h, p = stats.kruskal(*amostras)
    n, k = int(presentes.sum()), len(amostras)
    return float(p), float(max(h - k + 1, 0) / (n - k))


def categorica(valores: pd.Series, grupos: pd.Series) -> tuple[float, float]:
    """(valor-p, V de Cramér)."""
    valores = valores.astype("object").where(valores.notna(), "sem informação")
    comuns = valores.value_counts().index[:N_CATEGORIAS]
    tabela = pd.crosstab(grupos, valores.where(valores.isin(comuns), "outras"))
    qui, p, _, _ = stats.chi2_contingency(tabela)
    return float(p), float(np.sqrt(qui / (tabela.to_numpy().sum() * (min(tabela.shape) - 1))))


def holm(p: pd.Series) -> pd.Series:
    ordenado = p.sort_values()
    ajustado = (ordenado * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return ajustado.reindex(p.index)


def pares(clientes: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney entre cada par de perfis, em cada variável numérica.

    ``delta`` é o delta de Cliff: a chance de um cliente do perfil ``a`` ter valor maior que um do perfil ``b``, menos
    a chance do contrário.
    """
    nomes = list(clientes.perfil.value_counts().index)
    combinacoes = list(combinations(nomes, 2))
    linhas = []
    for variavel, coluna in NUMERICAS.items():
        grupos = {n: clientes.loc[clientes.perfil == n, coluna].dropna().to_numpy(float) for n in nomes}
        for a, b in combinacoes:
            u, p = stats.mannwhitneyu(grupos[a], grupos[b], alternative="two-sided")
            linhas.append({"variavel": variavel, "a": a, "b": b, "p_bonferroni": min(p * len(combinacoes), 1.0),
                           "delta": 2 * u / (len(grupos[a]) * len(grupos[b])) - 1})
    return pd.DataFrame(linhas)


def testar(clientes: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por variável. ``clientes``: a tabela de clientes com a coluna ``perfil``."""
    perfil = clientes.perfil
    porte = pd.qcut(clientes.contratos_vigentes.rank(method="first"), perfil.nunique(), labels=False)
    linhas = {}
    for nome, coluna in NUMERICAS.items():
        p, efeito = numerica(clientes[coluna], perfil)
        linhas[nome] = {"teste": "Kruskal-Wallis", "p": p, "efeito": efeito,
                        "efeito_porte": numerica(clientes[coluna], porte)[1]}
    for nome, extrair in CATEGORICAS.items():
        valores = extrair(clientes)
        p, efeito = categorica(valores, perfil)
        linhas[nome] = {"teste": "qui-quadrado", "p": p, "efeito": efeito,
                        "efeito_porte": categorica(valores, porte)[1]}
    saida = pd.DataFrame.from_dict(linhas, orient="index")
    saida.insert(2, "p_holm", holm(saida.p))
    return saida
