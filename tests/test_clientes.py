"""Testes da tabela por cliente. Requerem o banco carregado (raw, bronze e silver)."""

from pathlib import Path

import duckdb
import pytest

from juntaai.analise.clientes import CANDIDATAS, DESCRITIVAS, montar_clientes
from juntaai.transformacao.silver import BANCO


@pytest.fixture(scope="module")
def clientes():
    if not Path(BANCO).exists():
        pytest.skip(f"banco não encontrado em {BANCO}")
    with duckdb.connect(str(BANCO), read_only=True) as con:
        return montar_clientes(con)


def test_universo(clientes):
    assert len(clientes) == 10378
    assert clientes.index.is_unique


def test_colunas_declaradas_existem(clientes):
    candidatas = [c for bloco in CANDIDATAS.values() for c in bloco]
    assert set(candidatas + DESCRITIVAS) <= set(clientes.columns)
    assert not set(candidatas) & set(DESCRITIVAS)


@pytest.mark.parametrize("coluna", [
    "pct_tickets_admin", "pct_alta_prioridade", "sup_taxa_resposta", "sup_pct_detrator",
    "rel_pct_detrator", "concentracao_linhas", "pct_contratos_suspensos_pendentes",
])
def test_proporcoes_entre_0_e_1(clientes, coluna):
    assert clientes[coluna].dropna().between(0, 1).all()


def test_contagens_de_tickets_consistentes(clientes):
    assert (clientes.tickets_12m == clientes.tickets_produto_12m + clientes.tickets_admin_12m).all()
    assert (clientes.tickets_12m == clientes.tickets_6m + clientes.tickets_6m_anteriores).all()
