"""Criação da camada gold: o perfil de cada cliente e o modelo que o atribui.

Universo: o de ``juntaai.analise.clientes`` (clientes com contrato vigente e ao menos um contrato não
gratuito de valor positivo, fora do segmento ``TOTVS``).

``gold.perfil_contratacao``
    Perfil do que o cliente tem contratado hoje (ver ``juntaai.modelo.perfis``), com as variáveis que o
    formaram. Os nomes dos perfis são atribuídos pelas médias de cada grupo, não pela numeração do algoritmo.

``gold.modelo_escala`` e ``gold.modelo_centros``
    Parâmetros do modelo ajustado, usados para classificar uma contratação sem reajustar.

Uso, a partir da raiz do projeto, depois da silver e com ``PYTHONPATH=src``:
    python -m juntaai.transformacao.gold
"""

import duckdb
import pandas as pd

from juntaai.analise.clientes import montar_clientes
from juntaai.modelo import perfis
from juntaai.transformacao.silver import BANCO


def carregar(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Uma linha por cliente do universo, com a composição dos contratos vigentes."""
    df = montar_clientes(con)
    colunas = ", ".join(f"avg(coalesce({regra}, false)::INT) AS {nome}" for nome, regra in perfis.COMPOSICAO.items())
    composicao = con.execute(
        f"SELECT cliente_id, {colunas} FROM silver.contratos WHERE vigente GROUP BY 1").df()
    return df.join(composicao.set_index("cliente_id"))


def montar(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    df = carregar(con)
    modelo, perfil = perfis.ajustar(df)
    contratacao = df[perfis.VARIAVEIS].copy()
    contratacao.insert(0, "perfil", perfil)
    return {
        "perfil_contratacao": contratacao.reset_index(),
        "modelo_escala": modelo.escala.rename_axis("variavel").reset_index(),
        "modelo_centros": modelo.centros.reset_index(),
    }


def ler_modelo(con: duckdb.DuckDBPyConnection) -> perfis.Modelo:
    escala = con.execute("SELECT * FROM gold.modelo_escala").df().set_index("variavel")
    centros = con.execute("SELECT * FROM gold.modelo_centros").df().set_index("perfil")
    return perfis.Modelo(escala, centros)


def main() -> None:
    with duckdb.connect(str(BANCO)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")
        for nome, tabela in montar(con).items():
            con.register("temporaria", tabela)
            con.execute(f"CREATE OR REPLACE TABLE gold.{nome} AS SELECT * FROM temporaria")
            con.unregister("temporaria")
            print(f"{nome}: {len(tabela)} linhas")


if __name__ == "__main__":
    main()
