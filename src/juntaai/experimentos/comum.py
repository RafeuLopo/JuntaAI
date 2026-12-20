"""Parâmetros e utilidades compartilhados pelos experimentos de agrupamento."""

import os
from datetime import datetime

import numpy as np

from juntaai.transformacao.silver import RAIZ

SAIDA = RAIZ / "data" / "experimentos"
PROCESSOS = int(os.environ.get("PROCESSOS", 5))
AMOSTRAS, SEMENTES, FRACAO = 100, 20, 0.8


def avisar(texto: str) -> None:
    print(f"[{datetime.now():%H:%M}] {texto}", flush=True)


def subamostra(n: int, semente: int, fracao: float = FRACAO) -> np.ndarray:
    return np.sort(np.random.RandomState(1000 + semente).choice(n, int(fracao * n), replace=False))
