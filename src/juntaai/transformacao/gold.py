"""Criação da camada gold: três tabelas por cliente, sobre a silver.

Universo: o de ``juntaai.analise.clientes`` (clientes com contrato vigente e ao menos um contrato não
gratuito de valor positivo, fora do segmento ``TOTVS``).

``gold.perfil_contratacao``
    Perfil do que o cliente tem contratado hoje: K-Means de 6 grupos sobre número de linhas de receita,
    tempo de casa e participação de SaaS, licença e manutenção, cloud, serviços e software complementar
    nos contratos vigentes. Variáveis assimétricas em ``log1p``, corte no percentil 99, escala robusta
    e semente fixa. Os nomes dos perfis são atribuídos pelas médias de cada grupo, não pela numeração
    do algoritmo.

``gold.segmento_regra``
    Segmento por regras, em ordem de prioridade: sem interação (nenhum ticket em 12 meses e nenhuma
    resposta de NPS de suporte ou relacional); com atrito (metade ou mais de notas de suporte até 6,
    com duas ou mais respostas, ou última nota relacional até 6 nos últimos 12 meses); alto valor
    (MRR no quartil superior do universo); demais.

``gold.lista_recuperacao``
    Clientes com linha de receita recorrente perdida: a linha tem contrato cancelado com assinatura
    a partir de 2020 e nenhum contrato vigente. Receita transacional, consultoria, serviços e setup não
    contam. A data do cancelamento não existe na origem; a de assinatura é o limite inferior. Ordem pelo
    MRR total do cliente (não o da linha perdida); quem não tem MRR fica no fim.

Uso, a partir da raiz do projeto, depois da silver e com ``PYTHONPATH=src``:
    python -m juntaai.transformacao.gold
"""

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from juntaai.analise.clientes import montar_clientes
from juntaai.experimentos.representacao import transformar
from juntaai.transformacao.silver import BANCO

N_PERFIS = 6
# variável de composição -> contratos vigentes que contam nela
COMPOSICAO = {
    "pct_saas": "linha_receita LIKE 'SAAS%'",
    "pct_licenca_manutencao": "linha_receita LIKE 'CDU%' OR linha_receita LIKE 'SMS%'",
    "pct_cloud": "linha_receita LIKE 'CLOUD%'",
    "pct_servicos": "modalidade LIKE '%SERVI%'",
    "pct_complementar": "linha_receita = 'SOFTWARE COMPLEMENTAR'",
}
VARIAVEIS_PERFIL = ["linhas_vigentes", "tempo_casa_anos", *COMPOSICAO]
# linhas de receita que não são recorrência de software
LINHAS_NAO_RECORRENTES = "RECEITA TRANSACIONAL|CONSULTORIA|SERVI|SETUP"


def carregar(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Uma linha por cliente do universo, com a composição dos contratos vigentes."""
    df = montar_clientes(con)
    colunas = ", ".join(f"avg(coalesce({regra}, false)::INT) AS {nome}" for nome, regra in COMPOSICAO.items())
    composicao = con.execute(
        f"SELECT cliente_id, {colunas} FROM silver.contratos WHERE vigente GROUP BY 1").df()
    return df.join(composicao.set_index("cliente_id"))


def nomear_perfis(medias: pd.DataFrame) -> dict:
    """Nome de cada grupo a partir das médias: do traço mais marcante para o menos."""
    restantes = medias.copy()
    nomes = {}
    for nome, coluna, maior in [
        ("Concentrado em serviços", "pct_servicos", True),
        ("SaaS de poucas linhas", "pct_saas", True),
        ("Licença e manutenção", "pct_licenca_manutencao", True),
        ("Software com serviços", "pct_servicos", True),
        ("Recente com várias linhas", "tempo_casa_anos", False),
    ]:
        grupo = restantes[coluna].idxmax() if maior else restantes[coluna].idxmin()
        nomes[grupo] = nome
        restantes = restantes.drop(grupo)
    nomes[restantes.index[0]] = "Carteira ampla e antiga"
    return nomes


def perfil_contratacao(df: pd.DataFrame) -> pd.DataFrame:
    x = np.column_stack([transformar(df[v], "robusta", True) for v in VARIAVEIS_PERFIL])
    with threadpool_limits(limits=1):
        grupos = pd.Series(KMeans(N_PERFIS, n_init=4, random_state=0).fit_predict(x), index=df.index)
    nomes = nomear_perfis(df[VARIAVEIS_PERFIL].astype(float).groupby(grupos).mean())
    saida = df[VARIAVEIS_PERFIL].copy()
    saida.insert(0, "perfil", grupos.map(nomes))
    return saida.reset_index()


def segmento_regra(df: pd.DataFrame) -> pd.DataFrame:
    sem_interacao = (df.tickets_12m == 0) & (df.sup_respostas == 0) & (df.rel_respostas == 0)
    atrito = (((df.sup_pct_detrator >= 0.5) & (df.sup_respostas >= 2))
              | ((df.rel_nota_ultima <= 6) & (df.rel_recencia_dias <= 365)))
    alto_valor = df.mrr >= df.mrr.quantile(0.75)
    segmento = np.select([sem_interacao, atrito, alto_valor], ["sem interação", "com atrito", "alto valor"],
                         "demais")
    return pd.DataFrame({"cliente_id": df.index, "segmento": segmento, "mrr": df.mrr.to_numpy()})


def linhas_perdidas(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Uma linha por cliente e linha de receita recorrente perdida."""
    return con.execute(f"""
        SELECT cliente_id, linha_receita
        FROM silver.contratos
        WHERE linha_receita IS NOT NULL AND NOT regexp_matches(linha_receita, '{LINHAS_NAO_RECORRENTES}')
        GROUP BY 1, 2
        HAVING NOT bool_or(vigente)
           AND bool_or(situacao = 'CANCELADO' AND data_assinatura >= DATE '2020-01-01')
        ORDER BY 1, 2""").df()


def lista_recuperacao(df: pd.DataFrame, perdidas: pd.DataFrame) -> pd.DataFrame:
    por_cliente = (perdidas[perdidas.cliente_id.isin(df.index)].groupby("cliente_id").linha_receita
                   .agg(["size", lambda s: "; ".join(sorted(s))]))
    por_cliente.columns = ["qtd_linhas_perdidas", "linhas_perdidas"]
    saida = por_cliente.join(df.mrr).reset_index().sort_values(
        ["mrr", "cliente_id"], ascending=[False, True], na_position="last")
    saida.insert(0, "posicao", range(1, len(saida) + 1))
    return saida[["posicao", "cliente_id", "mrr", "qtd_linhas_perdidas", "linhas_perdidas"]].reset_index(drop=True)


def montar(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    df = carregar(con)
    return {"perfil_contratacao": perfil_contratacao(df), "segmento_regra": segmento_regra(df),
            "lista_recuperacao": lista_recuperacao(df, linhas_perdidas(con))}


def main() -> None:
    with duckdb.connect(str(BANCO)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")
        for nome, tabela in montar(con).items():
            con.register("temporaria", tabela)
            con.execute(f"CREATE OR REPLACE TABLE gold.{nome} AS SELECT * FROM temporaria")
            con.unregister("temporaria")
            print(f"{nome}: {len(tabela)} clientes")


if __name__ == "__main__":
    main()
