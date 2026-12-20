"""Testes de qualidade da camada silver. Requerem o banco carregado (raw, bronze e silver)."""

from pathlib import Path

import duckdb
import pytest

from juntaai.transformacao.silver import BANCO, TABELAS

CHAVES = {
    "mrr": "cliente_id",
    "clientes_desde": "cliente_id",
    "contratacoes": "cliente_id",
    "propostas": "proposta_id, item, produto_id",
    "nps_suporte": "ticket_id",
}


@pytest.fixture(scope="module")
def con():
    if not Path(BANCO).exists():
        pytest.skip(f"banco não encontrado em {BANCO}")
    with duckdb.connect(str(BANCO), read_only=True) as conexao:
        yield conexao


def contar(con, consulta: str) -> int:
    return con.execute(f"SELECT count(*) FROM ({consulta})").fetchone()[0]


@pytest.mark.parametrize("tabela", TABELAS)
def test_nenhuma_linha_perdida(con, tabela):
    fonte = TABELAS[tabela][0]
    esperado = f"SELECT * FROM bronze.{fonte}"
    if fonte != "telemetria":
        esperado = f"SELECT DISTINCT * EXCLUDE (_arquivo, _carregado_em) FROM bronze.{fonte}"
    assert contar(con, f"SELECT * FROM silver.{tabela}") == contar(con, esperado)


@pytest.mark.parametrize("tabela", CHAVES)
def test_chave_unica(con, tabela):
    chave = CHAVES[tabela]
    assert contar(con, f"SELECT {chave} FROM silver.{tabela} GROUP BY {chave} HAVING count(*) > 1") == 0


def test_tickets_repetidos_estao_marcados(con):
    assert contar(con, """
        SELECT ticket_id FROM silver.tickets GROUP BY ticket_id
        HAVING count(*) > 1 AND NOT bool_and(ticket_repetido)""") == 0


@pytest.mark.parametrize("tabela", [t for t in TABELAS if not t.startswith("nps_")])
def test_cliente_preenchido(con, tabela):
    assert contar(con, f"SELECT 1 FROM silver.{tabela} WHERE cliente_id IS NULL") == 0


@pytest.mark.parametrize("tabela", [t for t in TABELAS if t.startswith("nps_")])
def test_notas_entre_0_e_10(con, tabela):
    colunas = [c for (c, *_) in con.execute(f"DESCRIBE silver.{tabela}").fetchall() if c.startswith("nota_")]
    for coluna in colunas:
        assert contar(con, f"SELECT 1 FROM silver.{tabela} WHERE {coluna} NOT BETWEEN 0 AND 10") == 0, coluna


def test_clientes_de_contratos_e_clientes_desde_coincidem(con):
    assert contar(con, """
        SELECT 1 FROM silver.clientes_desde d
        FULL JOIN (SELECT cliente_id, min(data_assinatura) primeiro FROM silver.contratos GROUP BY 1) c
        USING (cliente_id)
        WHERE d.cliente_desde IS DISTINCT FROM c.primeiro""") == 0
