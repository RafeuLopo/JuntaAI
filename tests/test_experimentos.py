"""Testes das representações, dos algoritmos e das métricas dos experimentos (dados sintéticos)."""

import numpy as np
import pandas as pd

from juntaai.experimentos import atendimento, carteira, checagens
from juntaai.experimentos import criterios as cr
from juntaai.experimentos.modelos import classes_latentes, kpod, kprototipos
from juntaai.experimentos.representacao import categorizar, contrair


def dois_grupos(ausentes=0.2, semente=0):
    rng = np.random.RandomState(semente)
    real = np.repeat([0, 1], 200)
    x = rng.normal(0, 0.5, (400, 3)) + 4 * real[:, None]
    x[rng.rand(400, 3) < ausentes] = np.nan
    x[np.isnan(x).all(1), 0] = 0
    return x, real


def test_kpod_recupera_grupos_com_ausentes_e_e_deterministico():
    x, real = dois_grupos()
    rotulos = kpod(x, 2, semente=1)
    assert cr.ari(real, rotulos) > 0.9
    assert np.array_equal(rotulos, kpod(x, 2, semente=1))


def test_classes_latentes_com_ausentes():
    x, real = dois_grupos()
    cat = np.isnan(x).astype(int)
    assert cr.ari(real, classes_latentes(x, cat, 2, semente=0)) > 0.9


def test_kprototipos():
    x, real = dois_grupos(ausentes=0)
    assert cr.ari(real, kprototipos(x, real[:, None], 2, semente=0)) == 1


def test_ausencia_vira_categoria_zero():
    nota = pd.Series([np.nan, 3.0, 8.0, 10.0])
    assert categorizar("sat_suporte", nota).tolist() == [0, 1, 2, 3]


def test_contracao_puxa_para_a_media_geral():
    media, n = pd.Series([10.0, 0.0, np.nan]), pd.Series([1, 9, 0])
    contraida = contrair(media, n, m=3)
    assert contraida[0] < 10 and contraida[1] > 0 and np.isnan(contraida[2])
    assert abs(contraida[0] - (1 * 10 + 3 * 1) / 4) < 1e-9


def test_eta2_e_jaccard():
    rotulos = np.array([0, 0, 1, 1])
    assert cr.eta2(np.array([1.0, 1.0, 3.0, 3.0]), rotulos) == 1
    assert cr.jaccard_por_grupo(rotulos, np.array([1, 1, 0, 0])) == {0: 1.0, 1: 1.0}


def test_segmentos_fora_do_publico_tem_prioridade_para_sem_ticket():
    df = pd.DataFrame({"tickets_12m": [0, 0, 3, 3], "mrr": [np.nan, 10.0, np.nan, 10.0]})
    assert atendimento.segmento_fora(df).tolist()[:3] == ["sem ticket", "sem ticket", "sem MRR"]
    assert atendimento.publico(df).index.tolist() == [3]


def test_formacao_nao_usa_satisfacao_nem_linha_perdida():
    usadas = {v for conjunto in atendimento.CONJUNTOS.values() for v in conjunto}
    assert not {v for v in usadas if v.startswith(("sup_", "rel_", "sat_", "sem_", "linha_perdida"))}


def test_grupos_definidos_por_zero_sao_recuperados_pelos_indicadores():
    alta = np.repeat([0.0, 0.5], 50)
    df = pd.DataFrame({"pct_alta_prioridade": alta, "pct_problema_incidente": np.tile([0.0, 0.2], 50),
                       "pct_tickets_admin": np.tile([0.3, 0.6], 50)})
    assert atendimento.acuracia_por_zeros(df, (alta > 0).astype(int)) == 1.0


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
