"""Assistente que responde perguntas sobre perfis e clientes.

O modelo de linguagem não vê os dados. Em dois passos:

1. escolhe, entre as consultas de ``DESCRICOES``, a que responde à pergunta e preenche seus parâmetros;
2. recebe o resultado que o código calculou (fatos e tabela) e escreve uma ou duas frases com ele.

Pergunta que nenhuma consulta cobre recebe a lista do que o assistente sabe fazer. A frase final passa pela mesma
verificação dos outros textos (``ia.problema_no_texto``): só vale número que veio do resultado ou da pergunta.

Duas camadas de cache, com a mesma validade: o texto da pergunta normalizado e a consulta já resolvida, de modo que
frases diferentes que levam à mesma consulta reaproveitam a resposta.
"""

import json
import re
import unicodedata

import pandas as pd

from juntaai.analise import indicadores, ltv
from juntaai.api import destaques, ia
from juntaai.api.cache import CacheComValidade
from juntaai.api.destaques import formatar

LIMITE_DE_LINHAS = 10
TAMANHO_MAXIMO_DA_PERGUNTA = 300
# métrica -> (campo do resumo do perfil, rótulo, casas decimais)
METRICAS = {
    "receita": ("mrr", "MRR somado", 0),
    "participacao_na_receita": ("pct_mrr", "% da receita recorrente", 1),
    "clientes": ("clientes", "Clientes", 0),
    "participacao_nos_clientes": ("pct_clientes", "% dos clientes", 1),
    "mrr_mediano": ("mrr_mediano", "MRR mediano", 0),
    "linhas": ("linhas", "Linhas de receita por cliente", 1),
    "anos_de_casa": ("anos", "Anos de casa, em média", 1),
    "clientes_com_ticket": ("pct_com_ticket", "% com ticket em 12 meses", 0),
    "tickets_por_contrato": ("tickets_contrato", "Tickets por contrato (mediana de quem abre ticket)", 1),
}
# nome na pergunta -> coluna da lista de clientes
ORDENS = {"mrr": "mrr", "tickets": "tickets_12m", "linhas": "linhas_vigentes"}
DESCRICOES = {
    "perfil": 'Indicadores de um perfil. Parâmetros: "perfil" (obrigatório).',
    "comparar_perfis": 'Compara perfis numa métrica, do maior para o menor, ou diz qual perfil tem mais ou menos. '
                       f'Parâmetros: "metrica" (obrigatório, uma de: {", ".join(METRICAS)}) e "perfis" (lista de '
                       "nomes; sem ela, todos os perfis).",
    "lista_clientes": 'Lista clientes com filtros. Parâmetros, todos opcionais: "perfil", "uf", "segmento", '
                      f'"mrr_min" (número), "ordem" (uma de: {", ".join(ORDENS)}; padrão mrr), "limite" (até '
                      f'{LIMITE_DE_LINHAS}).',
    "cliente": 'O que um cliente tem contratado e o que se destaca nele. Parâmetros: "codigo" (obrigatório).',
    "tickets": 'Tickets dos últimos 12 meses por etapa do atendimento. Parâmetros, todos opcionais: "perfil", '
               '"tipo" (dúvida, problema, incidente ou tarefa) e "prioridade" (Baixa, Normal, Alta ou Urgente).',
    "ltv": 'Receita projetada (LTV simulado). Parâmetros, todos opcionais: "perfil" (sem ele, a base toda), '
           '"retencao" (% ao ano, de 30 a 100; padrão 80) e "meses" (de 1 a 120; padrão 36).',
}
EXEMPLOS = [
    ("qual perfil tem mais receita?", {"consulta": "comparar_perfis", "parametros": {"metrica": "receita"}}),
    ("clientes de SP do perfil Licença e manutenção com MRR acima de 5 mil",
     {"consulta": "lista_clientes",
      "parametros": {"perfil": "Licença e manutenção", "uf": "SP", "mrr_min": 5000}}),
    ("quanto o perfil Concentrado em serviços projeta com 90% de retenção em 48 meses?",
     {"consulta": "ltv", "parametros": {"perfil": "Concentrado em serviços", "retencao": 90, "meses": 48}}),
    ("o que o João acha do produto?", {"consulta": None}),
]
AJUDA = ("Não sei responder isso. Eu consigo: indicadores de um perfil, comparar perfis numa métrica, listar clientes "
         "com filtros, mostrar um cliente pelo código, contar tickets por etapa e projetar o LTV. Não trato de "
         "satisfação, cancelamento nem de causas.")
INSTRUCOES_DA_RESPOSTA = """Você responde a perguntas de uma equipe comercial sobre a base de clientes de uma empresa de software.
Receba a pergunta, os fatos e a tabela de uma consulta já feita e responda em JSON no formato {"resposta": "..."}.
Os fatos e a tabela já respeitam os filtros da pergunta; "Filtros aplicados" diz quais foram. Se a tabela traz números,
a resposta está nela.
A resposta tem 1 ou 2 frases curtas, em português do Brasil, que respondem à pergunta com os fatos e a tabela.
Use somente o que está na ficha. Escreva os números em algarismos, como aparecem, sem símbolo de moeda. Não repita a tabela inteira, não
interprete e não recomende ações."""


class ConsultaInvalida(Exception):
    """Parâmetro que não existe na base ou fora do intervalo; a mensagem vai para o usuário."""


def normalizar(texto: str) -> str:
    """Minúsculas, sem acentos nem pontuação e com espaços únicos."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sem_acento.lower()).strip()


def _resolver(valor, opcoes: list[str], rotulo: str) -> str:
    """Nome oficial que corresponde a ``valor``, ignorando caixa e acentos; aceita parte do nome se for única."""
    procurado = normalizar(str(valor))
    por_nome = {normalizar(o): o for o in opcoes}
    if procurado in por_nome:
        return por_nome[procurado]
    parecidos = [o for n, o in por_nome.items() if procurado and (procurado in n or n in procurado)]
    if len(parecidos) == 1:
        return parecidos[0]
    raise ConsultaInvalida(f"Não encontrei {rotulo} \"{valor}\". Opções: {', '.join(opcoes)}.")


def _numero(valor, rotulo: str, minimo: float, maximo: float) -> float:
    try:
        numero = float(str(valor).replace(",", "."))
    except ValueError:
        raise ConsultaInvalida(f"O valor de {rotulo} precisa ser um número.") from None
    if not minimo <= numero <= maximo:
        raise ConsultaInvalida(f"O valor de {rotulo} deve ficar entre {formatar(minimo)} e {formatar(maximo)}.")
    return numero


def _filtros(parametros: dict, rotulos: dict[str, str]) -> list[str]:
    """Fato que lista os filtros aplicados, para o modelo saber que o resultado já é filtrado."""
    ativos = [f"{rotulo} {formatar(parametros[campo]) if isinstance(parametros[campo], float) else parametros[campo]}"
              for campo, rotulo in rotulos.items() if campo in parametros]
    return [f"Filtros aplicados: {', '.join(ativos)}"] if ativos else ["Nenhum filtro aplicado"]


def _tabela(colunas: list[str], linhas: list[list], coluna_cliente: int | None = None) -> dict:
    return {"colunas": colunas, "linhas": linhas, "coluna_cliente": coluna_cliente}


class Assistente:
    def __init__(self, repo, gerar=ia.groq, cache: CacheComValidade | None = None):
        self.repo, self.gerar = repo, gerar
        self.cache = cache or CacheComValidade()
        self.perfis = list(repo.agregados["perfis"])
        self.ufs = sorted(repo.clientes.uf.dropna().unique())
        self.segmentos = sorted(repo.clientes.segmento.dropna().unique())

    # ---- passo 1: escolha da consulta
    def _mensagens_de_escolha(self, pergunta: str) -> list[dict]:
        consultas = "\n".join(f"- {nome}: {texto}" for nome, texto in DESCRICOES.items())
        exemplos = "\n".join(f"Pergunta: {p}\nResposta: {json.dumps(r, ensure_ascii=False)}" for p, r in EXEMPLOS)
        sistema = (
            "Você escolhe a consulta que responde à pergunta de um usuário sobre a base de clientes de uma empresa "
            'de software. Responda só com JSON: {"consulta": "<nome>", "parametros": {...}}, ou {"consulta": null} '
            "se nenhuma consulta serve. Não responda à pergunta. Use só nomes de perfil, UF e segmento das listas.\n\n"
            f"Consultas:\n{consultas}\n\nPerfis: {', '.join(self.perfis)}\nUFs: {', '.join(self.ufs)}\n"
            f"Segmentos: {', '.join(self.segmentos)}\n\nExemplos:\n{exemplos}")
        return [{"role": "system", "content": sistema}, {"role": "user", "content": pergunta}]

    @staticmethod
    def _validar_escolha(resposta: dict) -> str | None:
        nome = resposta["consulta"]
        if nome is not None and nome not in DESCRICOES:
            return f"a consulta {nome} não existe; use uma de {', '.join(DESCRICOES)} ou null"
        if nome is not None and not isinstance(resposta.get("parametros", {}), dict):
            return "parametros deve ser um objeto"
        return None

    # ---- parâmetros: validação e forma canônica
    def _perfil_opcional(self, p: dict) -> dict:
        return {"perfil": _resolver(p["perfil"], self.perfis, "o perfil")} if p.get("perfil") else {}

    def preparar_perfil(self, p: dict) -> dict:
        if not p.get("perfil"):
            raise ConsultaInvalida(f"Diga de qual perfil. Opções: {', '.join(self.perfis)}.")
        return self._perfil_opcional(p)

    def preparar_comparar_perfis(self, p: dict) -> dict:
        metrica = _resolver(p.get("metrica", ""), list(METRICAS), "a métrica") if p.get("metrica") else None
        if metrica is None:
            raise ConsultaInvalida(f"Diga qual métrica comparar. Opções: {', '.join(METRICAS)}.")
        perfis = p.get("perfis") or []
        perfis = [perfis] if isinstance(perfis, str) else perfis
        return {"metrica": metrica, "perfis": sorted({_resolver(n, self.perfis, "o perfil") for n in perfis})}

    def preparar_lista_clientes(self, p: dict) -> dict:
        saida = self._perfil_opcional(p)
        if p.get("uf"):
            saida["uf"] = _resolver(p["uf"], self.ufs, "a UF")
        if p.get("segmento"):
            saida["segmento"] = _resolver(p["segmento"], self.segmentos, "o segmento")
        if p.get("mrr_min") not in (None, ""):
            saida["mrr_min"] = _numero(p["mrr_min"], "MRR mínimo", 0, 1e9)
        saida["ordem"] = _resolver(p.get("ordem") or "mrr", list(ORDENS), "a ordem")
        saida["limite"] = int(_numero(p.get("limite") or LIMITE_DE_LINHAS, "limite", 1, LIMITE_DE_LINHAS))
        return saida

    def preparar_cliente(self, p: dict) -> dict:
        codigo = str(p.get("codigo", "")).strip().upper()
        if self.repo.ficha(codigo) is None:
            raise ConsultaInvalida(f"Não encontrei o cliente \"{codigo}\".")
        return {"codigo": codigo}

    def preparar_tickets(self, p: dict) -> dict:
        saida = self._perfil_opcional(p)
        if p.get("tipo"):
            saida["tipo"] = _resolver(p["tipo"], list(destaques.TIPOS_DE_TICKET.values()), "o tipo")
        if p.get("prioridade"):
            saida["prioridade"] = _resolver(p["prioridade"], list(indicadores.PRIORIDADES.values()), "a prioridade")
        return saida

    def preparar_ltv(self, p: dict) -> dict:
        saida = self._perfil_opcional(p)
        saida["retencao"] = _numero(p.get("retencao") or 80, "a retenção", 30, 100)
        saida["meses"] = int(_numero(p.get("meses") or ltv.MESES, "o prazo em meses", 1, 120))
        return saida

    # ---- execução: cada consulta devolve título, fatos e tabela
    def executar_perfil(self, p: dict) -> dict:
        r = self.repo.agregados["perfis"][p["perfil"]]
        linhas = [["Clientes", formatar(r["clientes"])], ["% dos clientes", formatar(r["pct_clientes"], 1)],
                  ["% da receita recorrente", formatar(r["pct_mrr"], 1)], ["MRR mediano", formatar(r["mrr_mediano"])],
                  ["Linhas de receita por cliente", formatar(r["linhas"], 1)],
                  ["Anos de casa, em média", formatar(r["anos"], 1)],
                  ["% com ticket em 12 meses", formatar(r["pct_com_ticket"])],
                  ["Tickets por contrato (mediana de quem abre ticket)", formatar(r["tickets_contrato"], 1)]]
        linhas += [[f"Contratos em {nome}, %", formatar(v)] for nome, v in r["composicao"].items()]
        return {"titulo": f"Perfil {p['perfil']}", "fatos": [], "tabela": _tabela(["Indicador", "Valor"], linhas)}

    def executar_comparar_perfis(self, p: dict) -> dict:
        campo, rotulo, casas = METRICAS[p["metrica"]]
        todos = self.repo.agregados["perfis"]
        itens = sorted(((n, todos[n][campo]) for n in (p["perfis"] or todos)), key=lambda i: -i[1])
        fatos = []
        if len(itens) > 1:
            fatos = [f"Maior: {itens[0][0]} ({formatar(itens[0][1], casas)})",
                     f"Menor: {itens[-1][0]} ({formatar(itens[-1][1], casas)})"]
        linhas = [[nome, formatar(valor, casas)] for nome, valor in itens]
        return {"titulo": f"Perfis por {rotulo}", "fatos": fatos, "tabela": _tabela(["Perfil", rotulo], linhas)}

    def executar_lista_clientes(self, p: dict) -> dict:
        df = self.repo.filtrar(p.get("perfil", ""), p.get("uf", ""), p.get("segmento", ""), p.get("mrr_min"), "",
                               ORDENS[p["ordem"]], False)
        fatos = [*_filtros(p, {"perfil": "perfil", "uf": "UF", "segmento": "segmento", "mrr_min": "MRR mínimo",
                               "ordem": "ordenado por"}),
                 f"Clientes encontrados: {formatar(len(df))}", f"MRR somado: {formatar(df.mrr.sum())}"]
        linhas = [[codigo, r.perfil, "" if pd.isna(r.uf) else r.uf, "" if pd.isna(r.mrr) else formatar(r.mrr),
                   formatar(r.linhas_vigentes), formatar(r.tickets_12m)] for codigo, r in df.head(p["limite"]).iterrows()]
        colunas = ["Cliente", "Perfil", "UF", "MRR", "Linhas", "Tickets em 12 meses"]
        return {"titulo": "Clientes", "fatos": fatos, "tabela": _tabela(colunas, linhas, 0) if linhas else None}

    def executar_cliente(self, p: dict) -> dict:
        ficha = self.repo.ficha(p["codigo"])
        perfil = self.repo.agregados["perfis"][ficha["perfil"]]
        marcas = destaques.do_cliente(ficha, perfil, self.repo.tipos_de_ticket(p["codigo"]),
                                      self.repo.linhas_ausentes(ficha))
        fatos = [f"Perfil: {ficha['perfil']}", f"Anos de casa: {formatar(ficha['tempo_casa_anos'], 1)}",
                 "MRR: " + (formatar(ficha["mrr"]) if ficha["mrr"] is not None else "não informado"),
                 *(d["fato"] for d in marcas)]
        linhas = [[c["linha"] + (" (serviço)" if c["servico"] else ""), formatar(c["qtd"])] for c in ficha["contratos"]]
        return {"titulo": f"Cliente {p['codigo']}", "fatos": fatos,
                "tabela": _tabela(["Linha de receita", "Contratos vigentes"], linhas)}

    def executar_tickets(self, p: dict) -> dict:
        ingles = {pt: en for en, pt in destaques.TIPOS_DE_TICKET.items()}
        df = self.repo.fluxo(p.get("perfil", ""), ingles.get(p.get("tipo"), ""), p.get("prioridade", ""))
        por_etapa = df.groupby("etapa").dias.agg(["size", "median"])
        linhas = [[etapa, formatar(por_etapa.loc[etapa, "size"]), formatar(por_etapa.loc[etapa, "median"])]
                  for etapa in indicadores.ETAPAS.values() if etapa in por_etapa.index]
        abertos = int(df.etapa.isin(indicadores.ABERTAS).sum())
        fatos = [*_filtros(p, {"perfil": "perfil", "tipo": "tipo", "prioridade": "prioridade"}),
                 f"Tickets: {formatar(len(df))}", f"Em andamento: {formatar(abertos)}"]
        return {"titulo": "Tickets por etapa", "fatos": fatos,
                "tabela": _tabela(["Etapa", "Tickets", "Dias desde a abertura (mediana)"], linhas) if linhas else None}

    def executar_ltv(self, p: dict) -> dict:
        r = ltv.simular(self.repo.clientes, p["retencao"] / 100, p["meses"])
        r = r["perfis"][p["perfil"]] if "perfil" in p else r["todos"]
        fatos = [f"Perfil: {p['perfil']}" if "perfil" in p else "Base toda, todos os perfis",
                 f"Premissa: retenção anual de {formatar(p['retencao'])}% e prazo de {formatar(p['meses'])} meses, "
                 "receita sem margem nem desconto",
                 f"Receita projetada: {formatar(r['total'])}", f"Cliente de MRR mediano: {formatar(r['mediano'])}",
                 f"Clientes com MRR: {formatar(r['clientes'])}"]
        linhas = [[f"Ano {i}", formatar(v)] for i, v in enumerate(r["anos"], 1)]
        return {"titulo": "LTV simulado" + (f" de {p['perfil']}" if "perfil" in p else ""), "fatos": fatos,
                "tabela": _tabela(["Ano", "Receita projetada"], linhas)}

    # ---- passo 2: frase final
    @staticmethod
    def _ficha_da_resposta(pergunta: str, resultado: dict) -> str:
        linhas = [f"Pergunta: {pergunta}", f"Consulta: {resultado['titulo']}"]
        linhas += ["Fatos:", *(f"- {f}" for f in resultado["fatos"])] if resultado["fatos"] else []
        if resultado["tabela"]:
            tabela = resultado["tabela"]
            linhas.append("Tabela (" + " | ".join(tabela["colunas"]) + "):")
            linhas += [" | ".join(str(c) for c in linha) for linha in tabela["linhas"]]
        return "\n".join(linhas)

    def _frase(self, pergunta: str, resultado: dict) -> str | None:
        ficha = self._ficha_da_resposta(pergunta, resultado)

        def validar(resposta: dict) -> str | None:
            texto = resposta["resposta"]
            return ia.problema_no_texto(texto, ficha) if isinstance(texto, str) and texto.strip() else "resposta vazia"

        mensagens = [{"role": "system", "content": INSTRUCOES_DA_RESPOSTA}, {"role": "user", "content": ficha}]
        resposta = ia.pedir(mensagens, validar, self.gerar)
        return resposta["resposta"] if resposta else None

    # ---- ponto de entrada
    @staticmethod
    def _aviso(texto: str) -> dict:
        return {"resposta": texto, "titulo": None, "fatos": [], "tabela": None}

    def responder(self, pergunta: str) -> dict:
        """``{"resposta", "titulo", "fatos", "tabela"}``; nunca levanta erro por falha do serviço ou da consulta."""
        pergunta = pergunta.strip()[:TAMANHO_MAXIMO_DA_PERGUNTA]
        chave = ("pergunta", normalizar(pergunta))
        guardada = self.cache.obter(chave)
        if guardada:
            return guardada
        escolha = ia.pedir(self._mensagens_de_escolha(pergunta), self._validar_escolha, self.gerar)
        if escolha is None:
            return self._aviso("Não consegui interpretar a pergunta agora. Tente de novo em instantes.")
        nome = escolha["consulta"]
        if nome is None:
            resposta = self._aviso(AJUDA)
            self.cache.guardar(chave, resposta)
            return resposta
        try:
            parametros = getattr(self, f"preparar_{nome}")(escolha.get("parametros") or {})
            chave_da_consulta = ("consulta", nome, json.dumps(parametros, sort_keys=True, ensure_ascii=False))
            guardada = self.cache.obter(chave_da_consulta)
            if guardada:
                self.cache.guardar(chave, guardada)
                return guardada
            resultado = getattr(self, f"executar_{nome}")(parametros)
        except ConsultaInvalida as erro:
            return self._aviso(str(erro))
        frase = self._frase(pergunta, resultado)
        resposta = {"resposta": frase or f"Resultado da consulta: {resultado['titulo']}.", **resultado}
        if frase:
            self.cache.guardar(chave, resposta)
            self.cache.guardar(chave_da_consulta, resposta)
        return resposta
