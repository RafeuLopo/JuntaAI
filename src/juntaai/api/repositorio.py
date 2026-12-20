"""Dados servidos pela API, lidos do banco uma vez na subida."""

import math

import duckdb
import pandas as pd

from juntaai.analise import indicadores
from juntaai.analise.clientes import INICIO_12M
from juntaai.api import resumo
from juntaai.transformacao import gold

CAMPOS_FICHA = ["perfil", "segmento", "uf", "mrr", "ltv", "linhas_vigentes", "contratos_vigentes",
                "tempo_casa_anos", "tickets_12m", "tickets_por_contrato", "sup_respostas", "sup_nota_media",
                "rel_respostas", "rel_nota_media"]
CAMPOS_LISTA = ["perfil", "segmento", "uf", "mrr", "linhas_vigentes", "tickets_12m", "rel_nota_media"]
TICKETS_NA_FICHA = 8


def limpar(objeto):
    """Converte tipos do numpy e valores ausentes para o que o JSON aceita."""
    if isinstance(objeto, dict):
        return {k: limpar(v) for k, v in objeto.items()}
    if isinstance(objeto, list):
        return [limpar(v) for v in objeto]
    if hasattr(objeto, "item"):
        objeto = objeto.item()
    if isinstance(objeto, float) and math.isnan(objeto):
        return None
    return None if objeto is pd.NA else objeto


class Repositorio:
    def __init__(self, caminho):
        with duckdb.connect(str(caminho), read_only=True) as con:
            base = indicadores.carregar(con)
            self.modelo = gold.ler_modelo(con)
            contratos = con.execute("""
                SELECT cliente_id, coalesce(linha_receita, 'SEM LINHA') AS linha,
                       coalesce(modalidade LIKE '%SERVI%', false) AS servico, count(*) AS qtd
                FROM silver.contratos WHERE vigente GROUP BY 1, 2, 3 ORDER BY qtd DESC, linha""").df()
            tickets = con.execute(f"""
                SELECT cliente_id, strftime(data_criacao, '%Y-%m-%d') AS data_criacao,
                       coalesce(tipo, 'sem tipo') AS tipo, status, fila
                FROM silver.tickets WHERE status <> 'deleted' AND data_criacao >= DATE '{INICIO_12M}'
                QUALIFY row_number() OVER (PARTITION BY cliente_id ORDER BY data_criacao DESC, ticket_id)
                        <= {TICKETS_NA_FICHA}
                ORDER BY data_criacao DESC, ticket_id""").df()
        self.clientes = base.clientes
        self.tickets = base.tickets.sort_values(["dias", "ticket_id"])
        self.agregados = limpar(indicadores.por_perfil(base))
        servico = (contratos.qtd * contratos.servico).groupby(contratos.linha).sum()
        # linha de receita -> parte dos contratos vigentes em modalidade de serviço
        self.linhas = limpar((servico / contratos.groupby("linha").qtd.sum()).sort_index().to_dict())
        self._contratos = {k: v.drop(columns="cliente_id") for k, v in contratos.groupby("cliente_id")}
        self._tickets = {k: v.drop(columns="cliente_id") for k, v in tickets.groupby("cliente_id")}

    def fluxo(self, perfil="", tipo="", prioridade="") -> pd.DataFrame:
        df = self.tickets
        for campo, valor in (("perfil", perfil), ("tipo", tipo), ("prioridade", prioridade)):
            if valor:
                df = df[df[campo] == valor]
        return df

    def opcoes(self) -> dict:
        perfis = {nome: {**p, "resumo": resumo.do_perfil(nome, p, self.agregados["todos"])}
                  for nome, p in self.agregados["perfis"].items()}
        return {"tipos": sorted(self.tickets.tipo.unique()), "etapas": list(indicadores.ETAPAS.values()),
                "abertas": indicadores.ABERTAS, "prioridades": list(indicadores.PRIORIDADES.values()),
                "perfis": perfis, "cenarios": self.agregados["cenarios"], "linhas": self.linhas,
                "ufs": sorted(self.clientes.uf.dropna().unique()),
                "segmentos": sorted(self.clientes.segmento.dropna().unique())}

    def filtrar(self, perfil="", uf="", segmento="", mrr_min=None, q="", ordem="mrr", crescente=False) -> pd.DataFrame:
        df = self.clientes
        for campo, valor in (("perfil", perfil), ("uf", uf), ("segmento", segmento)):
            if valor:
                df = df[df[campo] == valor]
        if mrr_min is not None:
            df = df[df.mrr >= mrr_min]
        if q:
            df = df[df.index.str.contains(q.upper(), regex=False)]
        coluna = ordem if ordem in CAMPOS_LISTA else "mrr"
        return df.sort_values(coluna, ascending=crescente, na_position="last", kind="stable")[CAMPOS_LISTA]

    def ficha(self, codigo: str) -> dict | None:
        codigo = codigo.strip().upper()
        if codigo not in self.clientes.index:
            return None

        def registros(tabela: dict) -> list:
            return tabela[codigo].to_dict("records") if codigo in tabela else []

        return limpar({"cliente_id": codigo, **self.clientes.loc[codigo, CAMPOS_FICHA].to_dict(),
                       "contratos": registros(self._contratos), "tickets": registros(self._tickets)})
