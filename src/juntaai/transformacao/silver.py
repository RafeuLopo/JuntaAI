"""Criação da camada silver: uma tabela limpa e tipada por fonte, a partir da bronze.

Regras comuns a todas as tabelas:

- nomes de tabela e coluna em ``snake_case``; o código do cliente é sempre ``cliente_id``,
  em maiúsculas e sem o sufixo de loja ``00``;
- texto vazio, ``NULL`` e ``None`` viram nulo;
- conversões de tipo são estritas: um valor fora do formato esperado interrompe a carga;
- valores suspeitos são mantidos e marcados em colunas próprias;
- linhas idênticas são removidas, exceto na telemetria, que não tem identificador nem
  horário para distinguir repetição de erro;
- não há agregação nem filtro de clientes.

Uso, a partir da raiz do projeto, depois das cargas raw e bronze:
    python src/juntaai/transformacao/silver.py
"""

from pathlib import Path

import duckdb

RAIZ = Path(__file__).resolve().parents[3]
BANCO = RAIZ / "data" / "juntaai.duckdb"

MACROS = """
CREATE TEMP MACRO txt(x) AS CASE WHEN trim(x) IN ('', 'NULL', 'None') THEN NULL ELSE trim(x) END;
CREATE TEMP MACRO num(x) AS CAST(replace(txt(x), ',', '.') AS DOUBLE);
CREATE TEMP MACRO inteiro(x) AS CAST(txt(x) AS INTEGER);
CREATE TEMP MACRO data(x) AS CAST(txt(x) AS DATE);
CREATE TEMP MACRO cliente(x) AS
    CASE WHEN length(txt(x)) = 8 AND txt(x) LIKE '%00' THEN upper(left(txt(x), 6)) ELSE upper(txt(x)) END;
"""

# tabela silver -> (fonte na bronze, colunas)
TABELAS = {
    "contratos": ("dados_clientes", """
        cliente(CD_CLIENTE) AS cliente_id,
        txt(DS_PROD) AS produto,
        txt(DS_LIN_REC) AS linha_receita,
        txt(MARCA_TOTVS) AS marca,
        txt(MODAL_COMERC) AS modalidade,
        txt(PERIODICIDADE) AS periodicidade,
        txt(SITUACAO_CONTRATO) AS situacao,
        coalesce(txt(SITUACAO_CONTRATO) IN ('ATIVO', 'FATURAR', 'SUSPENSO', 'PENDENTE'), false) AS vigente,
        num(VL_TOTAL_CONTRATO) AS valor_total,
        coalesce(num(VL_TOTAL_CONTRATO) <= 0, true) AS valor_invalido,
        data(DT_ASSINATURA_CONTRATO) AS data_assinatura,
        txt(DS_SEGMENTO) AS segmento,
        txt(DS_SUBSEGMENTO) AS subsegmento,
        txt(DS_CNAE) AS cnae,
        txt(FAT_FAIXA) AS faixa_faturamento,
        txt(PAIS) AS pais,
        txt(UF) AS uf,
        txt(CIDADE) AS cidade
    """),
    "mrr": ("mrr", """
        cliente(CLIENTE) AS cliente_id,
        num(MRR_12M) AS mrr_12m
    """),
    "clientes_desde": ("clientes_desde", """
        cliente(CLIENTE) AS cliente_id,
        data(CLIENTE_DESDE) AS cliente_desde
    """),
    "contratacoes": ("contratacoes_ultimos_12_meses", """
        cliente(CD_CLIENTE) AS cliente_id,
        inteiro(QTD_CONTRATACOES_12M) AS quantidade_12m,
        num(VLR_CONTRATACOES_12M) AS valor_12m
    """),
    "propostas": ("historico", """
        txt(NR_PROPOSTA) AS proposta_id,
        inteiro(ITEM_PROPOSTA) AS item,
        cliente(CD_CLI) AS cliente_id,
        data(DT_UPLOAD) AS data_upload,
        txt(HOSPEDAGEM) AS hospedagem,
        txt(FAT_FAIXA) AS faixa_faturamento,
        txt(CD_PROD) AS produto_id,
        num(QTD) AS quantidade,
        inteiro(MESES_BONIF) AS meses_bonificados,
        num(VL_PCT_DESC_TEMP) AS pct_desconto_temporario,
        num(VL_PCT_DESCONTO) AS pct_desconto,
        num(PRC_UNITARIO) AS preco_unitario,
        num(VL_DESCONTO_TEMPORARIO) AS valor_desconto_temporario,
        num(VL_DESCONTO) AS valor_desconto,
        num(VL_TOTAL) AS valor_total,
        num(VL_FULL) AS valor_cheio,
        abs(num(VL_TOTAL) - num(PRC_UNITARIO) * num(QTD)) < 0.05 AS total_confere,
        abs(num(VL_DESCONTO) - num(PRC_UNITARIO) * num(QTD) * num(VL_PCT_DESCONTO) / 100) < 0.05 AS desconto_confere
    """),
    "tickets": ("tickets", """
        inteiro(BK_TICKET) AS ticket_id,
        cliente(CODIGO_ORGANIZACAO) AS cliente_id,
        txt(NOME_GRUPO) AS fila,
        txt(TIPO_TICKET) AS tipo,
        txt(STATUS_TICKET) AS status,
        txt(PRIORIDADE_TICKET) AS prioridade,
        data(DT_CRIACAO) AS data_criacao,
        data(DT_ATUALIZACAO) AS data_atualizacao,
        count(*) OVER (PARTITION BY BK_TICKET) > 1 AS ticket_repetido
    """),
    "nps_suporte": ("nps_transacional_suporte", """
        inteiro(ticket) AS ticket_id,
        cliente(cliente) AS cliente_id,
        inteiro(resposta_NPS) AS nota_nps,
        txt(grupo_NPS) AS grupo_nps,
        inteiro(Nota_ConhecimentoAgente) AS nota_conhecimento_agente,
        inteiro(Nota_Solucao) AS nota_solucao,
        inteiro(Nota_TempoRetorno) AS nota_tempo_retorno,
        inteiro(Nota_Facilidade) AS nota_facilidade,
        inteiro(Nota_Satisfacao) AS nota_satisfacao
    """),
    "nps_relacional": ("nps_relacional", """
        cliente(metadata_codcliente) AS cliente_id,
        CAST(respondedAt AS TIMESTAMP) AS respondido_em,
        inteiro(resposta_NPS) AS nota_nps,
        inteiro(resposta_unidade) AS nota_unidade,
        inteiro(Nota_SupTec_Agilidade) AS nota_suporte_agilidade,
        inteiro(Nota_SupTec_Atendimento) AS nota_suporte_atendimento,
        inteiro(Nota_Comercial) AS nota_comercial,
        inteiro(Nota_Custos) AS nota_custos,
        inteiro(Nota_AdmFin_Atendimento) AS nota_adm_financeiro,
        inteiro(Nota_Software) AS nota_software,
        num(Nota_Software_Atualizacao) AS nota_software_atualizacao
    """),
    "nps_produto": ("nps_transacional_produto", """
        cliente("Cód. T") AS cliente_id,
        strptime("Data da Resposta", '%m/%d/%Y %I:%M:%S %p') AS respondido_em,
        txt("Linha de Produto") AS linha_produto,
        txt("Nome do Produto") AS produto,
        inteiro("Nota") AS nota_nps
    """),
    "nps_aquisicao": ("nps_transacional_aquisicao", """
        cliente("Cód. Cliente") AS cliente_id,
        coalesce(regexp_full_match(cliente("Cód. Cliente"), '[A-Z0-9]{5,6}'), false) AS cliente_id_valido,
        data("Data da Resposta") AS data_resposta,
        inteiro("Nota NPS") AS nota_nps,
        inteiro("Nota Agilidade") AS nota_agilidade,
        inteiro("Nota Conhecimento") AS nota_conhecimento,
        inteiro("Nota Custo") AS nota_custo,
        inteiro("Nota Facilidade") AS nota_facilidade,
        inteiro("Nota Flexibilidade") AS nota_flexibilidade
    """),
    "nps_implantacao": ("nps_transacional_implantacao", """
        cliente("Cód. Cliente") AS cliente_id,
        data("Data da Resposta") AS data_resposta,
        inteiro("Nota NPS") AS nota_nps,
        inteiro("Nota Metodologia") AS nota_metodologia,
        inteiro("Nota Gestao") AS nota_gestao,
        inteiro("Nota Conhecimento") AS nota_conhecimento,
        inteiro("Nota Qualidade") AS nota_qualidade,
        inteiro("Nota Comunicacao") AS nota_comunicacao,
        inteiro("Nota Prazos") AS nota_prazos
    """),
    "nps_onboarding": ("nps_transacional_onboarding", """
        cliente("Cod Cliente") AS cliente_id,
        CAST("Data de resposta" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS respondido_em,
        inteiro("Em uma escala de 0 a 10, quanto você recomenda o Onboarding da TOTVS para um amigo ou colega?.") AS nota_nps,
        inteiro("Em uma escala de 0 a 10, o quanto você acredita que o atendimento CS Onboarding ajudou no início da sua trajetória com a TOTVS?") AS nota_ajuda,
        inteiro("- Duração do tempo na realização da reunião de Onboarding;") AS nota_duracao,
        inteiro("- Clareza no acesso aos canais de comunicação da TOTVS;") AS nota_clareza_canais,
        inteiro("- Clareza nas informações em geral transmitidas pelo CS que lhe atendeu no Onboarding;") AS nota_clareza_informacoes,
        inteiro("- Expectativas atendidas no Onboarding da TOTVS.") AS nota_expectativas
    """),
    # tcloud e clienteprime não têm nenhum valor preenchido e ficam só na bronze
    "telemetria": ("telemetria", """
        cliente(clienteid) AS cliente_id,
        data(referencedatestart) AS data_acesso,
        num(eventduration) AS duracao_segundos,
        num(eventduration) BETWEEN 0 AND 432000 AS duracao_valida,
        txt(moduloid) AS modulo_id,
        txt(productlineid) AS linha_produto_id,
        txt(slotid) AS slot_id,
        txt(statuslicenca) AS status_licenca
    """),
}


def main() -> None:
    with duckdb.connect(str(BANCO)) as con:
        con.execute(MACROS)
        con.execute("CREATE SCHEMA IF NOT EXISTS silver")
        for tabela, (fonte, colunas) in TABELAS.items():
            origem = f"bronze.{fonte}"
            if fonte != "telemetria":
                origem = f"(SELECT DISTINCT * EXCLUDE (_arquivo, _carregado_em) FROM {origem})"
            con.execute(f"CREATE OR REPLACE TABLE silver.{tabela} AS SELECT {colunas} FROM {origem}")
            print(f"{tabela}: {con.execute(f'SELECT count(*) FROM silver.{tabela}').fetchone()[0]} linhas")


if __name__ == "__main__":
    main()
