"""Métricas e limites dos critérios de aceite."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

LIMITES = {
    "ari_amostras": 0.80, "ari_sementes": 0.90, "jaccard_minimo": 0.75,
    "grupo_min": 0.03, "grupo_max": 0.50, "eta2_max": 0.50, "d_minimo": 0.5, "acuracia_arvore": 0.80,
}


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
