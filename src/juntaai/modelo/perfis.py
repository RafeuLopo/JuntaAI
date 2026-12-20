"""Modelo dos seis perfis de contratação: variáveis, escala, agrupamento e classificação.

O ajuste usa K-Means sobre número de linhas de receita, tempo de casa e participação de cada tipo de contrato.
Cada variável assimétrica passa por ``log1p``; todas são cortadas no percentil 99 e escaladas por mediana e
intervalo interquartil. Os parâmetros da escala e os centros ficam guardados, de modo que um cliente novo, ou uma
contratação simulada, é medido na mesma escala sem reajustar o modelo.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

N_PERFIS = 6
# variável de composição -> contratos vigentes que contam nela
COMPOSICAO = {
    "pct_saas": "linha_receita LIKE 'SAAS%'",
    "pct_licenca_manutencao": "linha_receita LIKE 'CDU%' OR linha_receita LIKE 'SMS%'",
    "pct_cloud": "linha_receita LIKE 'CLOUD%'",
    "pct_servicos": "modalidade LIKE '%SERVI%'",
    "pct_complementar": "linha_receita = 'SOFTWARE COMPLEMENTAR'",
}
NOMES_COMPOSICAO = {
    "pct_saas": "SaaS", "pct_licenca_manutencao": "Licença e manutenção", "pct_cloud": "Cloud",
    "pct_servicos": "Serviços", "pct_complementar": "Complementar",
}
VARIAVEIS = ["linhas_vigentes", "tempo_casa_anos", *COMPOSICAO]


def nomear_perfis(medias: pd.DataFrame) -> dict:
    """Nome de cada grupo a partir das médias: do traço mais marcante para o menos."""
    restantes = medias.copy()
    nomes = {}
    for nome, coluna, maior in [
        ("Concentrado em serviços", "pct_servicos", True),
        ("SaaS de poucas linhas", "pct_saas", True),
        ("Licença e manutenção", "pct_licenca_manutencao", True),
        ("Software com serviços", "pct_servicos", True),
        ("Recente com várias linhas", "tempo_casa_anos", False),
    ]:
        grupo = restantes[coluna].idxmax() if maior else restantes[coluna].idxmin()
        nomes[grupo] = nome
        restantes = restantes.drop(grupo)
    nomes[restantes.index[0]] = "Carteira ampla e antiga"
    return nomes


def variaveis_de_contratos(contratos: list[dict], anos: float) -> dict:
    """Variáveis do modelo para uma lista de contratos com ``linha``, ``servico`` e ``qtd``.

    As mesmas regras de ``COMPOSICAO``, aplicadas fora do banco.
    """
    total = sum(c["qtd"] for c in contratos)

    def parte(condicao) -> float:
        return sum(c["qtd"] for c in contratos if condicao(c)) / total

    return {
        "linhas_vigentes": len({c["linha"] for c in contratos if c["linha"] is not None}),
        "tempo_casa_anos": float(anos),
        "pct_saas": parte(lambda c: str(c["linha"]).startswith("SAAS")),
        "pct_licenca_manutencao": parte(lambda c: str(c["linha"]).startswith(("CDU", "SMS"))),
        "pct_cloud": parte(lambda c: str(c["linha"]).startswith("CLOUD")),
        "pct_servicos": parte(lambda c: c["servico"]),
        "pct_complementar": parte(lambda c: c["linha"] == "SOFTWARE COMPLEMENTAR"),
    }


@dataclass
class Modelo:
    """``escala``: uma linha por variável (log, teto, centro, largura). ``centros``: um perfil por linha."""

    escala: pd.DataFrame
    centros: pd.DataFrame

    def transformar(self, df: pd.DataFrame) -> np.ndarray:
        colunas = []
        for v in VARIAVEIS:
            p = self.escala.loc[v]
            x = df[v].to_numpy(float)
            if p.log:
                x = np.log1p(x)
            colunas.append((np.minimum(x, p.teto) - p.centro) / p.largura)
        return np.column_stack(colunas)

    def distancias(self, variaveis: dict) -> dict:
        """Distância até o centro de cada perfil, do mais próximo ao mais distante."""
        ponto = self.transformar(pd.DataFrame([variaveis]))[0]
        d = np.linalg.norm(self.centros[VARIAVEIS].to_numpy(float) - ponto, axis=1)
        return {self.centros.index[i]: float(d[i]) for i in np.argsort(d)}

    def classificar(self, contratos: list[dict], anos: float) -> dict:
        variaveis = variaveis_de_contratos(contratos, anos)
        distancias = self.distancias(variaveis)
        return {"perfil": next(iter(distancias)), "variaveis": variaveis, "distancias": distancias}


def ajustar_escala(df: pd.DataFrame) -> pd.DataFrame:
    linhas = {}
    for v in VARIAVEIS:
        x = df[v].astype(float)
        log = bool(x.min() >= 0 and x.max() > 1 and x.skew() > 1)
        if log:
            x = np.log1p(x)
        teto = x.quantile(0.99)
        q1, centro, q3 = x.clip(upper=teto).quantile([0.25, 0.5, 0.75])
        linhas[v] = {"log": log, "teto": teto, "centro": centro, "largura": (q3 - q1) or 1.0}
    return pd.DataFrame.from_dict(linhas, orient="index")


def ajustar(df: pd.DataFrame) -> tuple[Modelo, pd.Series]:
    """Ajusta o modelo e devolve o perfil de cada cliente de ``df``."""
    modelo = Modelo(ajustar_escala(df), pd.DataFrame())
    x = modelo.transformar(df)
    with threadpool_limits(limits=1):
        agrupamento = KMeans(N_PERFIS, n_init=4, random_state=0).fit(x)
    grupos = pd.Series(agrupamento.labels_, index=df.index)
    nomes = nomear_perfis(df[VARIAVEIS].astype(float).groupby(grupos).mean())
    modelo.centros = pd.DataFrame(agrupamento.cluster_centers_, columns=VARIAVEIS,
                                  index=pd.Index([nomes[i] for i in range(N_PERFIS)], name="perfil"))
    return modelo, grupos.map(nomes)
