"""Testes da camada gold. Requerem o banco carregado (raw, bronze e silver)."""

import duckdb
import pytest

from juntaai.modelo import perfis
from juntaai.transformacao import gold
from juntaai.transformacao.silver import BANCO


@pytest.fixture(scope="module")
def tabelas():
    with duckdb.connect(str(BANCO), read_only=True) as con:
        return gold.montar(con)


def test_perfil_cobre_o_universo_uma_vez(tabelas):
    perfil = tabelas["perfil_contratacao"]
    assert perfil.cliente_id.is_unique
    assert len(perfil) == 10378


def test_seis_perfis_nomeados(tabelas):
    perfil = tabelas["perfil_contratacao"].perfil
    assert perfil.nunique() == perfis.N_PERFIS
    assert perfil.notna().all()


def test_modelo_guardado_reproduz_os_perfis(tabelas):
    """Classificar cada cliente pelos parâmetros guardados devolve o perfil gravado."""
    modelo = perfis.Modelo(tabelas["modelo_escala"].set_index("variavel"),
                           tabelas["modelo_centros"].set_index("perfil"))
    contratacao = tabelas["perfil_contratacao"]
    x = modelo.transformar(contratacao)
    distancias = ((x[:, None, :] - modelo.centros[perfis.VARIAVEIS].to_numpy()[None]) ** 2).sum(axis=2)
    assert (modelo.centros.index.to_numpy()[distancias.argmin(axis=1)] == contratacao.perfil).all()
