"""Testes da camada gold. Requerem o banco carregado (raw, bronze e silver)."""

import duckdb
import pandas as pd
import pytest

from juntaai.transformacao import gold
from juntaai.transformacao.silver import BANCO


@pytest.fixture(scope="module")
def tabelas():
    with duckdb.connect(str(BANCO), read_only=True) as con:
        return gold.montar(con)


@pytest.fixture(scope="module")
def silver():
    with duckdb.connect(str(BANCO), read_only=True) as con:
        return con.execute("SELECT cliente_id, linha_receita, vigente, situacao FROM silver.contratos").df()


def test_perfil_e_segmento_cobrem_o_universo_uma_vez(tabelas):
    perfil, segmento = tabelas["perfil_contratacao"], tabelas["segmento_regra"]
    assert perfil.cliente_id.is_unique and segmento.cliente_id.is_unique
    assert set(perfil.cliente_id) == set(segmento.cliente_id)


def test_seis_perfis_nomeados(tabelas):
    perfil = tabelas["perfil_contratacao"].perfil
    assert perfil.nunique() == gold.N_PERFIS
    assert perfil.notna().all()


def test_segmentos_seguem_as_regras(tabelas):
    segmento = tabelas["segmento_regra"]
    assert set(segmento.segmento) == {"sem interação", "com atrito", "alto valor", "demais"}
    corte = segmento.mrr.quantile(0.75)
    assert (segmento[segmento.segmento == "alto valor"].mrr >= corte).all()
    assert not (segmento[segmento.segmento == "demais"].mrr >= corte).any()


def test_lista_so_tem_linhas_recorrentes_sem_contrato_vigente(tabelas, silver):
    lista = tabelas["lista_recuperacao"]
    pares = lista.assign(linha_receita=lista.linhas_perdidas.str.split("; ")).explode("linha_receita")
    assert not pares.linha_receita.str.contains(gold.LINHAS_NAO_RECORRENTES).any()
    vigentes = silver[silver.vigente][["cliente_id", "linha_receita"]].drop_duplicates()
    assert pares.merge(vigentes, on=["cliente_id", "linha_receita"]).empty
    canceladas = silver[silver.situacao == "CANCELADO"][["cliente_id", "linha_receita"]].drop_duplicates()
    assert len(pares.merge(canceladas, on=["cliente_id", "linha_receita"])) == len(pares)


def test_lista_ordenada_por_mrr(tabelas):
    lista = tabelas["lista_recuperacao"]
    assert lista.cliente_id.is_unique
    assert lista.posicao.tolist() == list(range(1, len(lista) + 1))
    assert lista.mrr.dropna().is_monotonic_decreasing
    assert lista.mrr.isna().sum() == 0 or lista.mrr.isna().iloc[-int(lista.mrr.isna().sum()):].all()


def test_nomes_dos_perfis_nao_dependem_da_numeracao():
    medias = pd.DataFrame({
        "pct_servicos": [0.9, 0.0, 0.0, 0.4, 0.2, 0.1], "pct_saas": [0.0, 0.9, 0.1, 0.2, 0.6, 0.3],
        "pct_licenca_manutencao": [0.1, 0.0, 0.9, 0.3, 0.2, 0.5], "tempo_casa_anos": [11, 4, 10, 13, 2, 15]},
        index=[0, 1, 2, 3, 4, 5])
    nomes = gold.nomear_perfis(medias)
    invertidos = gold.nomear_perfis(medias.iloc[::-1])
    assert nomes == invertidos
    assert nomes[4] == "Recente com várias linhas" and nomes[5] == "Carteira ampla e antiga"
