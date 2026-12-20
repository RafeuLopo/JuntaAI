"""Segmentação por regras, métricas e critérios de aceite."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from juntaai.experimentos.representacao import base

LIMITES = {
    "ari_amostras": 0.80, "ari_sementes": 0.90, "jaccard_minimo": 0.75,
    "grupo_min": 0.03, "grupo_max": 0.50, "ruido_max": 0.20, "k_min": 3, "k_max": 7,
    "eta2_max": 0.50, "d_minimo": 0.5, "estratos_minimo": 3, "acuracia_arvore": 0.80,
}
SEGMENTOS_REGRA = ["sem interação", "com atrito", "alto valor", "demais"]
ALEM_DO_PORTE = ["tickets_por_contrato", "pct_tickets_admin", "variacao_tickets_6m",
                 "pct_alta_prioridade", "sat_suporte", "sat_relacional"]


def sem_interacao(df: pd.DataFrame) -> np.ndarray:
    return ((df.tickets_12m == 0) & (df.sup_respostas == 0) & (df.rel_respostas == 0)).to_numpy()


def regras(df: pd.DataFrame) -> np.ndarray:
    """Rótulo de 0 a 3 na ordem de ``SEGMENTOS_REGRA``, aplicada como prioridade."""
    atrito = ((df.sup_pct_detrator >= 0.5) & (df.sup_respostas >= 2)) | \
             ((df.rel_nota_ultima <= 6) & (df.rel_recencia_dias <= 365))
    alto = df.mrr >= df.mrr.quantile(0.75)
    return np.select([sem_interacao(df), atrito, alto], [0, 1, 2], 3)


class Referencias:
    """Dados de apoio calculados uma vez por tabela de clientes."""

    def __init__(self, df: pd.DataFrame):
        b = base(df)
        self.contratos = np.log1p(df.contratos_vigentes.to_numpy(float))
        self.mrr = np.log1p(df.mrr.to_numpy(float))
        tercil = pd.qcut(df.mrr, 3, labels=False)
        self.estrato = tercil.fillna(3).astype(int).to_numpy()
        valores = b[ALEM_DO_PORTE].astype(float)
        valores["tickets_por_contrato"] = np.log1p(valores.tickets_por_contrato.where(~b.sem_ticket))
        valores.loc[b.sem_sup, "sat_suporte"] = np.nan
        valores.loc[b.sem_rel, "sat_relacional"] = np.nan
        self.comportamento = valores.to_numpy()
        self.regras = regras(df)


def eta2(valores: np.ndarray, rotulos: np.ndarray) -> float:
    obs = ~np.isnan(valores)
    v, r = valores[obs], rotulos[obs]
    entre = sum((r == g).sum() * (v[r == g].mean() - v.mean()) ** 2 for g in np.unique(r))
    return float(entre / ((v - v.mean()) ** 2).sum())


def maior_d(comportamento: np.ndarray, a: np.ndarray, b: np.ndarray, minimo: int = 30) -> float:
    """Maior diferença padronizada entre dois conjuntos de linhas, sobre as variáveis de comportamento."""
    maior = 0.0
    for j in range(comportamento.shape[1]):
        x, y = comportamento[a, j], comportamento[b, j]
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        if len(x) < minimo or len(y) < minimo:
            continue
        desvio = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        if desvio > 1e-9:
            maior = max(maior, abs(x.mean() - y.mean()) / desvio)
    return maior


def estratos_com_diferenca(ref: Referencias, rotulos: np.ndarray) -> int:
    grupos = [g for g in np.unique(rotulos) if g >= 0]
    total = 0
    for estrato in range(4):
        dentro = ref.estrato == estrato
        total += any(maior_d(ref.comportamento, dentro & (rotulos == g), dentro & (rotulos == h)) >= LIMITES["d_minimo"]
                     for i, g in enumerate(grupos) for h in grupos[i + 1:])
    return int(total)


def ganho_sobre_regras(ref: Referencias, rotulos: np.ndarray) -> bool:
    minimo = LIMITES["grupo_min"] * len(rotulos)
    for segmento in range(4):
        dentro = ref.regras == segmento
        partes = [dentro & (rotulos == g) for g in np.unique(rotulos) if g >= 0]
        partes = [p for p in partes if p.sum() >= minimo]
        if any(maior_d(ref.comportamento, a, b) >= LIMITES["d_minimo"]
               for i, a in enumerate(partes) for b in partes[i + 1:]):
            return True
    return False


def acuracia_arvore(originais: pd.DataFrame, rotulos: np.ndarray) -> float:
    validos = rotulos >= 0
    y = rotulos[validos]
    if len(np.unique(y)) < 2 or np.unique(y, return_counts=True)[1].min() < 5:
        return 0.0
    arvore = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=0)
    cortes = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(arvore, originais[validos], y, cv=cortes, scoring="balanced_accuracy").mean())


def internas(x: np.ndarray, rotulos: np.ndarray) -> dict:
    """Silhouette, Davies-Bouldin e Calinski-Harabasz no espaço do modelo, apenas informativos."""
    validos = rotulos >= 0
    if len(np.unique(rotulos[validos])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    # só para as métricas: o ausente vai para a média da coluna
    x = np.where(np.isnan(x), np.nanmean(x, axis=0), x)[validos]
    r = rotulos[validos]
    return {"silhouette": float(silhouette_score(x, r, sample_size=min(3000, len(r)), random_state=0)),
            "davies_bouldin": float(davies_bouldin_score(x, r)),
            "calinski_harabasz": float(calinski_harabasz_score(x, r))}


def estruturais(ref: Referencias, originais: pd.DataFrame, rotulos: np.ndarray) -> dict:
    """Métricas e resultado dos critérios que dependem só da solução completa."""
    n = len(rotulos)
    grupos, contagem = np.unique(rotulos[rotulos >= 0], return_counts=True)
    ruido = float((rotulos < 0).mean())
    m = {
        "grupos": len(grupos),
        "menor_grupo": float(contagem.min() / n) if len(grupos) else 0.0,
        "maior_grupo": float(contagem.max() / n) if len(grupos) else 1.0,
        "ruido": ruido,
        "eta2_contratos": eta2(ref.contratos, rotulos),
        "eta2_mrr": eta2(ref.mrr, rotulos),
        "estratos": estratos_com_diferenca(ref, rotulos),
        "arvore": acuracia_arvore(originais, rotulos),
        "ganho_regras": ganho_sobre_regras(ref, rotulos),
    }
    m["passa_k"] = LIMITES["k_min"] <= m["grupos"] <= LIMITES["k_max"]
    m["passa_equilibrio"] = (m["menor_grupo"] >= LIMITES["grupo_min"] and m["maior_grupo"] <= LIMITES["grupo_max"]
                             and ruido <= LIMITES["ruido_max"])
    m["passa_porte"] = max(m["eta2_contratos"], m["eta2_mrr"]) <= LIMITES["eta2_max"]
    m["passa_alem_porte"] = m["estratos"] >= LIMITES["estratos_minimo"]
    m["passa_interpretacao"] = m["arvore"] >= LIMITES["acuracia_arvore"]
    m["passa_ganho"] = bool(m["ganho_regras"])
    return m


def jaccard_por_grupo(completa: np.ndarray, amostra: np.ndarray) -> dict:
    """Para cada grupo da solução completa (restrito à amostra), o maior Jaccard entre os grupos da amostra."""
    saida = {}
    for g in np.unique(completa[completa >= 0]):
        a = completa == g
        saida[int(g)] = max(((a & (amostra == h)).sum() / (a | (amostra == h)).sum()
                             for h in np.unique(amostra[amostra >= 0])), default=0.0)
    return saida


def ari(a: np.ndarray, b: np.ndarray) -> float:
    return float(adjusted_rand_score(a, b))
