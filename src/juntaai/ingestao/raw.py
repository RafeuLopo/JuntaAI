"""Carga da camada raw: copia os CSVs de origem para um banco DuckDB.

Cada arquivo vira uma tabela no schema ``raw``; os arquivos de telemetria são
reunidos em uma única tabela. Todas as colunas são gravadas como texto, com os
nomes originais, sem limpeza nem conversão de tipo. A coluna ``_arquivo`` indica
a origem de cada linha.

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


def carregar(con: duckdb.DuckDBPyConnection, tabela: str, arquivos: list[Path], separador: str) -> int:
    """Recria ``raw.<tabela>`` com o conteúdo dos arquivos e retorna o total de linhas."""
    with tempfile.TemporaryDirectory() as temporaria:
        for i, arquivo in enumerate(arquivos):
            destino = f"CREATE OR REPLACE TABLE raw.{tabela} AS" if i == 0 else f"INSERT INTO raw.{tabela} BY NAME"
            con.execute(
                f"""{destino}
                SELECT *, ? AS _arquivo
                FROM read_csv(?, delim = ?, quote = '"', escape = '"', header = true,
                              all_varchar = true, strict_mode = false)""",
                [arquivo.name, str(em_utf8(arquivo, Path(temporaria))), separador],
            )
    return con.execute(f"SELECT count(*) FROM raw.{tabela}").fetchone()[0]


def main() -> None:
    BANCO.parent.mkdir(exist_ok=True)
    telemetria = sorted(ORIGEM.glob("telemetria_*.csv"))
    demais = sorted(set(ORIGEM.glob("*.csv")) - set(telemetria))
    if not telemetria or not demais:
        raise SystemExit(f"CSVs não encontrados em {ORIGEM}")

    with duckdb.connect(str(BANCO)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")
        for arquivo in demais:
            print(f"{arquivo.stem}: {carregar(con, arquivo.stem, [arquivo], ';')} linhas")
        print(f"telemetria: {carregar(con, 'telemetria', telemetria, ',')} linhas")


if __name__ == "__main__":
    main()
