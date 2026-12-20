"""Testes das métricas e das referências sem grupos dos experimentos (dados sintéticos)."""

import numpy as np
import pandas as pd

from juntaai.experimentos import carteira, checagens
from juntaai.experimentos import criterios as cr


def test_eta2_e_jaccard():
    rotulos = np.array([0, 0, 1, 1])
    assert cr.eta2(np.array([1.0, 1.0, 3.0, 3.0]), rotulos) == 1
    assert cr.jaccard_por_grupo(rotulos, np.array([1, 1, 0, 0])) == {0: 1.0, 1: 1.0}


def test_carteira_nao_usa_tickets_satisfacao_nem_linha_perdida():
    usadas = {v for conjunto in carteira.CONJUNTOS.values() for v in conjunto}
    assert not {v for v in usadas
                if "ticket" in v or v.startswith(("sup_", "rel_", "sat_", "sem_", "linha_perdida"))}


def test_referencia_sem_grupos_preserva_as_marginais():
    rng = np.random.default_rng(0)
    originais = pd.DataFrame({"a": rng.integers(1, 5, 400).astype(float), "b": rng.normal(size=400)})
    sorteado = carteira.sem_grupos(originais, 0)
    assert set(sorteado.a) <= set(originais.a) and set(sorteado.b) <= set(originais.b)


def test_composicao_sorteada_respeita_soma_e_numero_de_linhas():
    linhas = np.tile([1.0, 2.0, 3.0], 40)
    df = pd.DataFrame({"linhas_vigentes": linhas, "pct_saas": np.tile([1.0, 0.5, 0.2], 40),
                       "pct_licenca_manutencao": np.tile([0.0, 0.5, 0.3], 40),
                       "pct_cloud": np.tile([0.0, 0.0, 0.5], 40), "pct_complementar": 0.0, "pct_servicos": 0.0})
    sorteado = checagens.composicao_sem_grupos(df, pd.Series(0, index=df.index), 0)
    assert (sorteado.linhas_vigentes == df.linhas_vigentes).all()
    assert (sorteado[checagens.FAMILIAS].sum(axis=1) <= 1 + 1e-9).all()
    assert ((sorteado[checagens.FAMILIAS] > 0).sum(axis=1) <= sorteado.linhas_vigentes).all()


def test_auc_por_porte_ignora_o_que_o_porte_ja_explica():
    porte = np.repeat([0, 1], 100)
    y = np.tile([0, 1], 100)
    assert checagens.auc_por_porte(porte.astype(float), y, porte) == 0.5
