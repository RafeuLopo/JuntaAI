"""Tabela analítica da segmentação: uma linha por cliente do universo, montada a partir da silver.

Universo: clientes com contrato vigente e ao menos um contrato não gratuito de valor positivo,
fora do segmento ``TOTVS``. Todas as janelas de tempo terminam na data de corte.

Convenções:

- contagens são zero quando o cliente não aparece na fonte;
- médias, proporções, recências e valores são nulos quando não há o que medir;
- ``vigente_*`` e as contagens de carteira consideram apenas contratos vigentes;
- tickets com status ``deleted`` são ignorados e cada ``ticket_id`` é contado uma vez;
- as filas ``CST - ...`` (faturamento, cobrança, cadastro, contratos) são tratadas como atendimento
  administrativo e as demais como atendimento de produto;
- proporções, medianas e filas de tickets usam os 12 meses até o corte; a recência usa todo o histórico;
- as médias de NPS usam todas as respostas disponíveis de cada pesquisa;
- a resposta de NPS de suporte é datada pela abertura do ticket correspondente.
"""

from datetime import date

import duckdb
import pandas as pd

CORTE = date(2025, 3, 26)
INICIO_12M = date(2024, 3, 26)
INICIO_6M = date(2024, 9, 26)

# bloco -> variáveis candidatas à formação dos grupos
CANDIDATAS = {
    "carteira": [
        "linhas_vigentes", "produtos_vigentes", "marcas_vigentes", "contratos_vigentes",
        "concentracao_linhas", "valor_contratos_vigentes", "tempo_casa_anos",
        "contratos_assinados_12m", "meses_desde_ultima_assinatura", "pct_contratos_suspensos_pendentes",
    ],
    "valor": ["mrr", "mrr_por_linha", "contratacoes_qtd_12m", "contratacoes_valor_12m"],
    "propostas": ["propostas_12m", "propostas_recencia_dias", "propostas_valor_12m", "propostas_desconto_medio"],
    "suporte": [
        "tickets_12m", "tickets_produto_12m", "tickets_admin_12m", "pct_tickets_admin",
        "tickets_recencia_dias", "meses_com_ticket_12m", "variacao_tickets_6m",
        "pct_alta_prioridade", "pct_problema_incidente", "pct_tickets_abertos",
        "dias_ate_atualizacao", "filas_distintas", "tickets_por_linha", "tickets_por_contrato",
        "tickets_por_mil_mrr",
    ],
    "satisfacao": [
        "sup_respostas", "sup_taxa_resposta", "sup_nota_media", "sup_pct_detrator",
        "rel_respostas", "rel_nota_media", "rel_nota_ultima", "rel_pct_detrator", "rel_recencia_dias",
    ],
}

# servem para descrever os grupos, não para formá-los
DESCRITIVAS = ["segmento", "uf", "faixa_faturamento", "linha_perdida", "algum_cancelamento"]

CONSULTA = f"""
WITH universo AS (
    SELECT cliente_id FROM silver.contratos
    GROUP BY 1
    HAVING bool_or(vigente)
       AND bool_or(situacao IS DISTINCT FROM 'GRATUITO' AND valor_total > 0
                   AND segmento IS DISTINCT FROM 'TOTVS')
),
cadastro AS (
    SELECT cliente_id,
           any_value(segmento) AS segmento,
           any_value(uf) AS uf,
           -- as faixas são numeradas, então o máximo textual é a maior faixa informada
           coalesce(max(faixa_faturamento) FILTER (faixa_faturamento LIKE 'Faixa%'), 'Sem informação')
               AS faixa_faturamento,
           count(*) FILTER (situacao = 'CANCELADO') > 0 AS algum_cancelamento,
           date_diff('day', min(data_assinatura), DATE '{CORTE}') / 365.25 AS tempo_casa_anos
    FROM silver.contratos GROUP BY 1
),
linha AS (
    SELECT cliente_id, linha_receita,
           count(*) FILTER (vigente) AS vigentes,
           NOT bool_or(vigente) AND bool_or(situacao = 'CANCELADO') AS perdida
    FROM silver.contratos GROUP BY 1, 2
),
linhas AS (
    SELECT cliente_id,
           count(*) FILTER (vigentes > 0) AS linhas_vigentes,
           -- soma dos quadrados das participações de cada linha (índice de Herfindahl)
           sum(vigentes * vigentes) / (sum(vigentes) * sum(vigentes)) AS concentracao_linhas,
           bool_or(perdida) AS linha_perdida
    FROM linha GROUP BY 1
),
carteira AS (
    SELECT cliente_id,
           count(DISTINCT produto) AS produtos_vigentes,
           count(DISTINCT marca) AS marcas_vigentes,
           count(*) AS contratos_vigentes,
           sum(valor_total) FILTER (valor_total > 0) AS valor_contratos_vigentes,
           count(*) FILTER (data_assinatura >= DATE '{INICIO_12M}') AS contratos_assinados_12m,
           date_diff('day', max(data_assinatura), DATE '{CORTE}') / 30.44 AS meses_desde_ultima_assinatura,
           avg((situacao IN ('SUSPENSO', 'PENDENTE'))::INT) AS pct_contratos_suspensos_pendentes
    FROM silver.contratos WHERE vigente GROUP BY 1
),
propostas AS (
    SELECT cliente_id,
           count(DISTINCT proposta_id) AS propostas_12m,
           date_diff('day', max(data_upload), DATE '{CORTE}') AS propostas_recencia_dias,
           sum(valor_total) AS propostas_valor_12m,
           avg(pct_desconto) AS propostas_desconto_medio
    FROM silver.propostas WHERE data_upload > DATE '{INICIO_12M}' GROUP BY 1
),
ticket AS (
    SELECT ticket_id,
           any_value(cliente_id) AS cliente_id,
           min(data_criacao) AS criacao,
           max(data_atualizacao) AS atualizacao,
           any_value(fila) AS fila,
           any_value(fila LIKE 'CST%') AS administrativo,
           bool_or(prioridade IN ('high', 'urgent')) AS alta,
           bool_or(tipo IN ('problem', 'incident')) AS problema,
           bool_or(status IN ('new', 'open', 'pending', 'hold')) AS aberto
    FROM silver.tickets WHERE status <> 'deleted' GROUP BY 1
),
suporte AS (
    SELECT cliente_id,
           count(*) FILTER (criacao >= DATE '{INICIO_12M}') AS tickets_12m,
           count(*) FILTER (criacao >= DATE '{INICIO_12M}' AND NOT coalesce(administrativo, false))
               AS tickets_produto_12m,
           count(*) FILTER (criacao >= DATE '{INICIO_12M}' AND administrativo) AS tickets_admin_12m,
           count(*) FILTER (criacao >= DATE '{INICIO_6M}') AS tickets_6m,
           count(*) FILTER (criacao >= DATE '{INICIO_12M}' AND criacao < DATE '{INICIO_6M}')
               AS tickets_6m_anteriores,
           date_diff('day', max(criacao), DATE '{CORTE}') AS tickets_recencia_dias,
           count(DISTINCT date_trunc('month', criacao)) FILTER (criacao >= DATE '{INICIO_12M}')
               AS meses_com_ticket_12m,
           avg(administrativo::INT) FILTER (criacao >= DATE '{INICIO_12M}') AS pct_tickets_admin,
           avg(alta::INT) FILTER (criacao >= DATE '{INICIO_12M}') AS pct_alta_prioridade,
           avg(problema::INT) FILTER (criacao >= DATE '{INICIO_12M}') AS pct_problema_incidente,
           avg(aberto::INT) FILTER (criacao >= DATE '{INICIO_12M}') AS pct_tickets_abertos,
           median(date_diff('day', criacao, atualizacao)) FILTER (criacao >= DATE '{INICIO_12M}')
               AS dias_ate_atualizacao,
           count(DISTINCT fila) FILTER (criacao >= DATE '{INICIO_12M}') AS filas_distintas,
           count(*) AS tickets_total
    FROM ticket GROUP BY 1
),
sup AS (
    SELECT cliente_id,
           count(*) AS sup_respostas,
           avg(nota_nps) AS sup_nota_media,
           avg((nota_nps <= 6)::INT) AS sup_pct_detrator
    FROM silver.nps_suporte WHERE nota_nps IS NOT NULL GROUP BY 1
),
rel AS (
    SELECT cliente_id,
           count(*) AS rel_respostas,
           avg(nota_nps) AS rel_nota_media,
           arg_max(nota_nps, respondido_em) AS rel_nota_ultima,
           avg((nota_nps <= 6)::INT) AS rel_pct_detrator,
           date_diff('day', max(respondido_em)::DATE, DATE '{CORTE}') AS rel_recencia_dias
    FROM silver.nps_relacional WHERE nota_nps IS NOT NULL GROUP BY 1
)
SELECT *
FROM universo
JOIN cadastro USING (cliente_id)
JOIN linhas USING (cliente_id)
JOIN carteira USING (cliente_id)
LEFT JOIN (SELECT cliente_id, mrr_12m AS mrr FROM silver.mrr) USING (cliente_id)
LEFT JOIN (SELECT cliente_id, quantidade_12m AS contratacoes_qtd_12m, valor_12m AS contratacoes_valor_12m
           FROM silver.contratacoes) USING (cliente_id)
LEFT JOIN propostas USING (cliente_id)
LEFT JOIN suporte USING (cliente_id)
LEFT JOIN sup USING (cliente_id)
LEFT JOIN rel USING (cliente_id)
ORDER BY cliente_id
"""

CONTAGENS = [
    "contratacoes_qtd_12m", "propostas_12m", "tickets_12m", "tickets_produto_12m", "tickets_admin_12m",
    "tickets_6m", "tickets_6m_anteriores", "tickets_total", "meses_com_ticket_12m", "filas_distintas",
    "sup_respostas", "rel_respostas",
]


def montar_clientes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Devolve a tabela por cliente, indexada por ``cliente_id``."""
    df = con.execute(CONSULTA).df().set_index("cliente_id")
    df[CONTAGENS] = df[CONTAGENS].fillna(0).astype(int)
    # inteiros anuláveis viram float, para que o ausente seja sempre NaN
    anulaveis = [c for c in df if pd.api.types.is_extension_array_dtype(df[c]) and pd.api.types.is_numeric_dtype(df[c])]
    df[anulaveis] = df[anulaveis].astype(float)

    atividade = df.tickets_6m + df.tickets_6m_anteriores
    # diferença relativa entre os dois semestres, entre -1 (parou) e 1 (começou)
    df["variacao_tickets_6m"] = (df.tickets_6m - df.tickets_6m_anteriores) / atividade.where(atividade > 0)
    df["mrr_por_linha"] = df.mrr / df.linhas_vigentes
    df["tickets_por_linha"] = df.tickets_12m / df.linhas_vigentes
    df["tickets_por_contrato"] = df.tickets_12m / df.contratos_vigentes
    df["tickets_por_mil_mrr"] = 1000 * df.tickets_12m / df.mrr.where(df.mrr > 0)
    df["sup_taxa_resposta"] = (df.sup_respostas / df.tickets_total.where(df.tickets_total > 0)).clip(upper=1)
    return df
