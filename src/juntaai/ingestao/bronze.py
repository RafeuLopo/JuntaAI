"""Criação da camada bronze: uma relação por fonte de dados, sobre a camada raw.

As relações são views, então não ocupam espaço adicional. Arquivos que são
partes de uma mesma fonte (``telemetria_1``, ``telemetria_2``...) são reunidos
em uma só; as demais tabelas são expostas sem alteração.

Uso, a partir da raiz do projeto, depois da carga da raw:
    python src/juntaai/ingestao/bronze.py
"""

import re

import duckdb

from raw import BANCO


def main() -> None:
    with duckdb.connect(str(BANCO)) as con:
        tabelas = con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'raw' ORDER BY 1"
        ).fetchall()
        fontes: dict[str, list[str]] = {}
        for (tabela,) in tabelas:
            fontes.setdefault(re.sub(r"_\d+$", "", tabela), []).append(tabela)

        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        for fonte, partes in fontes.items():
            uniao = " UNION ALL BY NAME ".join(f"SELECT * FROM raw.{p}" for p in partes)
            con.execute(f"CREATE OR REPLACE VIEW bronze.{fonte} AS {uniao}")
            print(f"{fonte}: {len(partes)} tabela(s) da raw")


if __name__ == "__main__":
    main()
