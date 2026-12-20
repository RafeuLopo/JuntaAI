"""Carga da camada raw: copia os CSVs de origem para um banco DuckDB.

Cada arquivo vira uma tabela no schema ``raw``, com o mesmo nome do arquivo.
Todas as colunas são gravadas como texto, com os nomes originais, sem limpeza
nem conversão de tipo. A coluna ``_arquivo`` indica a origem de cada linha e
``_carregado_em``, o momento da carga.

A carga recria as tabelas, então pode ser executada quantas vezes for preciso.

Uso, a partir da raiz do projeto:
    python src/juntaai/ingestao/raw.py
"""

import shutil
import tempfile
from pathlib import Path

import duckdb

RAIZ = Path(__file__).resolve().parents[3]
ORIGEM = RAIZ / "Dados"
BANCO = RAIZ / "data" / "juntaai.duckdb"


def em_utf8(arquivo: Path, pasta_temporaria: Path) -> Path:
    """Retorna o próprio arquivo se já for UTF-8, senão uma cópia convertida de Windows-1252."""
    try:
        with arquivo.open(encoding="utf-8") as f:
            while f.read(1 << 20):
                pass
    except UnicodeDecodeError:
        copia = pasta_temporaria / arquivo.name
        with arquivo.open(encoding="cp1252", newline="") as origem, copia.open("w", encoding="utf-8", newline="") as destino:
            shutil.copyfileobj(origem, destino)
        return copia
    return arquivo


def carregar(con: duckdb.DuckDBPyConnection, arquivo: Path) -> int:
    """Recria ``raw.<nome do arquivo>`` e retorna o total de linhas."""
    # a telemetria é separada por vírgula; os demais arquivos, por ponto e vírgula
    separador = "," if arquivo.stem.startswith("telemetria_") else ";"
    with tempfile.TemporaryDirectory() as temporaria:
        con.execute(
            f"""CREATE OR REPLACE TABLE raw.{arquivo.stem} AS
            SELECT *, ? AS _arquivo, current_timestamp AS _carregado_em
            FROM read_csv(?, delim = ?, quote = '"', escape = '"', header = true,
                          all_varchar = true, strict_mode = false)""",
            [arquivo.name, str(em_utf8(arquivo, Path(temporaria))), separador],
        )
    return con.execute(f"SELECT count(*) FROM raw.{arquivo.stem}").fetchone()[0]


def main() -> None:
    BANCO.parent.mkdir(exist_ok=True)
    arquivos = sorted(ORIGEM.glob("*.csv"))
    if not arquivos:
        raise SystemExit(f"CSVs não encontrados em {ORIGEM}")

    with duckdb.connect(str(BANCO)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")
        for arquivo in arquivos:
            print(f"{arquivo.stem}: {carregar(con, arquivo)} linhas")


if __name__ == "__main__":
    main()
