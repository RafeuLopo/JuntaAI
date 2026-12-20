"""Preparação das variáveis para os algoritmos de agrupamento."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler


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
