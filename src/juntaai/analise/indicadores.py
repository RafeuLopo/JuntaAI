"""Indicadores por perfil, usados pelo relatório Power BI e pela API.

Tickets consideram os 12 meses até o corte. Cada nota é a média das médias dos clientes que responderam, para
que um cliente com muitas respostas não pese mais que os outros.
"""

from dataclasses import dataclass

import duckdb
import pandas as pd

from juntaai.analise import ltv
from juntaai.analise.clientes import CORTE, INICIO_12M, montar_clientes
from juntaai.modelo import perfis

# status de origem -> etapa do atendimento, na ordem do fluxo
ETAPAS = {"new": "Novo", "open": "Em atendimento", "pending": "Aguardando cliente", "hold": "Aguardando terceiro",
          "solved": "Resolvido", "closed": "Fechado"}
ABERTAS = list(ETAPAS.values())[:4]
PRIORIDADES = {"low": "Baixa", "normal": "Normal", "high": "Alta", "urgent": "Urgente"}
# idade em dias desde a abertura, até o corte
IDADES = ["até 7 dias", "8 a 30 dias", "31 a 90 dias", "mais de 90 dias"]


@dataclass
class Base:
    clientes: pd.DataFrame  # uma linha por cliente, com o perfil
    tickets: pd.DataFrame   # uma linha por ticket dos 12 meses
    notas: pd.DataFrame     # uma linha por cliente e etapa de pesquisa


def carregar(con: duckdb.DuckDBPyConnection) -> Base:
    gold = con.execute("SELECT * FROM gold.perfil_contratacao").df().set_index("cliente_id")
    clientes = montar_clientes(con).join(gold[["perfil", *perfis.COMPOSICAO]])
    clientes["ltv"] = ltv.projetar(clientes.mrr, ltv.CENARIOS["base"])
    tickets = con.execute(f"""
        SELECT ticket_id, any_value(cliente_id) AS cliente_id,
               coalesce(any_value(tipo), 'sem tipo') AS tipo, any_value(status) AS status,
               any_value(prioridade) AS prioridade, any_value(fila) AS fila,
               strftime(min(data_criacao), '%Y-%m-%d') AS data_criacao,
               date_diff('day', min(data_criacao), DATE '{CORTE}') AS dias
        FROM silver.tickets WHERE status <> 'deleted' AND data_criacao >= DATE '{INICIO_12M}'
        GROUP BY 1 ORDER BY ticket_id""").df()
    tickets["etapa"] = tickets.status.map(ETAPAS)
    tickets["prioridade"] = tickets.prioridade.map(PRIORIDADES).fillna("Sem prioridade")
    tickets["idade"] = pd.cut(tickets.dias, [-1, 7, 30, 90, float("inf")], labels=IDADES).astype(str)
    # aquisição, implantação, onboarding e produto só existem na bronze, com os nomes da origem
    notas = con.execute("""
        WITH respostas AS (
            SELECT 'Aquisição' AS etapa, "Cód. Cliente" AS cliente_id, try_cast("Nota NPS" AS DOUBLE) AS nota
            FROM bronze.nps_transacional_aquisicao
            UNION ALL SELECT 'Implantação', "Cód. Cliente", try_cast("Nota NPS" AS DOUBLE)
            FROM bronze.nps_transacional_implantacao
            UNION ALL SELECT 'Onboarding', "Cod Cliente", try_cast(
                "Em uma escala de 0 a 10, quanto você recomenda o Onboarding da TOTVS para um amigo ou colega?."
                AS DOUBLE)
            FROM bronze.nps_transacional_onboarding
            UNION ALL SELECT 'Produto', "Cód. T", try_cast(replace("Nota", ',', '.') AS DOUBLE)
            FROM bronze.nps_transacional_produto
            UNION ALL SELECT 'Suporte', cliente_id, nota_nps FROM silver.nps_suporte
            UNION ALL SELECT 'Relacional', cliente_id, nota_nps FROM silver.nps_relacional
        )
        SELECT etapa, cliente_id, avg(nota) AS nota FROM respostas
        WHERE nota IS NOT NULL GROUP BY 1, 2""").df()
    perfil = clientes.perfil
    return Base(clientes, tickets.join(perfil, on="cliente_id", how="inner"),
                notas.join(perfil, on="cliente_id", how="inner"))


def _resumir(clientes: pd.DataFrame, tickets: pd.DataFrame, notas: pd.DataFrame, total: int,
             mrr_total: float) -> dict:
    com_ticket = clientes[clientes.tickets_12m > 0]
    por_etapa = notas.groupby("etapa").nota.agg(["mean", "size"])

    def principais(coluna: str) -> dict:
        partes = clientes[coluna].fillna("Sem informação").value_counts(normalize=True).head(5)
        return (100 * partes).round(1).to_dict()

    mrr = float(clientes.mrr.sum())
    return {
        "clientes": len(clientes), "pct_clientes": 100 * len(clientes) / total,
        "mrr": mrr, "pct_mrr": 100 * mrr / mrr_total, "mrr_mediano": float(clientes.mrr.median()),
        "valor_vigente": float(clientes.valor_contratos_vigentes.sum()),
        "contratacoes_12m": float(clientes.contratacoes_valor_12m.sum()),
        "linhas": float(clientes.linhas_vigentes.mean()), "anos": float(clientes.tempo_casa_anos.mean()),
        "pct_com_ticket": 100 * float((clientes.tickets_12m > 0).mean()),
        "tickets_contrato": float(com_ticket.tickets_por_contrato.median()),
        "tickets_abertos": int(tickets.status.isin(["new", "open", "pending", "hold"]).sum()),
        "pct_resolvidos": 100 * float(tickets.status.isin(["solved", "closed"]).mean()),
        "dias_atualizacao": float(com_ticket.dias_ate_atualizacao.median()),
        "nota_relacional": float(clientes.rel_nota_media.mean()),
        "nota_suporte": float(clientes.sup_nota_media.mean()),
        "pct_resp_relacional": 100 * float((clientes.rel_respostas > 0).mean()),
        "pct_resp_suporte": 100 * float((clientes.sup_respostas > 0).mean()),
        "composicao": {nome: 100 * float(clientes[c].mean()) for c, nome in perfis.NOMES_COMPOSICAO.items()},
        "tipos": tickets.tipo.value_counts().to_dict(), "status": tickets.status.value_counts().to_dict(),
        "notas": {e: {"nota": float(l["mean"]), "clientes": int(l["size"])} for e, l in por_etapa.iterrows()},
        "segmento": principais("segmento"), "uf": principais("uf"),
        "ltv": {n: ltv.projetar(mrr, r) for n, r in ltv.CENARIOS.items()},
    }


def por_perfil(base: Base) -> dict:
    """``perfis`` (do maior para o menor), ``todos`` e os ``cenarios`` de LTV."""
    clientes, total, mrr_total = base.clientes, len(base.clientes), float(base.clientes.mrr.sum())
    saida = {}
    for nome in clientes.perfil.value_counts().index:
        saida[nome] = _resumir(clientes[clientes.perfil == nome], base.tickets[base.tickets.perfil == nome],
                               base.notas[base.notas.perfil == nome], total, mrr_total)
    return {"perfis": saida, "todos": _resumir(clientes, base.tickets, base.notas, total, mrr_total),
            "cenarios": ltv.CENARIOS}
