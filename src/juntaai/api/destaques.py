"""Destaques de um cliente ou de um perfil: os fatos que mais fogem do esperado, com a ação sugerida.

Cada regra compara um valor com a referência (a mediana ou a média do perfil, no caso de um cliente; a base toda, no
caso de um perfil) e, passando do limite, gera um destaque com o fato já escrito, a ação (quando há) e um peso. Os
destaques saem em ordem decrescente de peso. O texto dos fatos alimenta a ficha enviada ao modelo de linguagem, e as
ações são mostradas na plataforma como estão, sem passar pelo modelo.
"""

from math import log2

LIMITE_CLIENTE = 5
LIMITE_PERFIL = 4
LIMITE_ACOES = 3
# razão mínima para um valor contar como bem acima (ou, invertida, bem abaixo) da referência
RAZAO_FORTE = 2
ACAO_POR_TIPO_DE_TICKET = {
    "dúvida": "oferecer treinamento ou material de apoio",
    "problema": "acompanhar os casos com o time técnico",
    "incidente": "acompanhar os casos com o time técnico",
}
TIPOS_DE_TICKET = {"problem": "problema", "incident": "incidente", "question": "dúvida", "task": "tarefa"}


def formatar(valor: float, casas: int = 0) -> str:
    return f"{valor:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{formatar(n)} {singular if n == 1 else plural}"


def _destaque(fato: str, acao: str | None, peso: float) -> dict:
    return {"fato": fato, "acao": acao, "peso": peso}


def _ordenar(destaques: list[dict], limite: int) -> list[dict]:
    return sorted(destaques, key=lambda d: -d["peso"])[:limite]


def _numero(cliente: dict, campo: str) -> float:
    valor = cliente.get(campo)
    return 0 if valor is None else valor


def do_cliente(cliente: dict, perfil: dict, tipos: dict, linhas_ausentes: dict) -> list[dict]:
    """``tipos``: tickets do cliente em 12 meses por tipo; ``linhas_ausentes``: linha -> % do perfil que a contrata."""
    saida = []
    mrr, mediana = cliente["mrr"], perfil["mrr_mediano"]
    if mrr is None:
        saida.append(_destaque("MRR não informado", "conferir o cadastro de receita", 3))
    elif mediana:
        razao = mrr / mediana
        if razao >= RAZAO_FORTE:
            saida.append(_destaque(f"MRR de {formatar(mrr)}, {formatar(razao, 1)} vezes a mediana do perfil "
                                   f"({formatar(mediana)})", "dar acompanhamento próximo à conta", log2(razao)))
        elif razao <= 1 / RAZAO_FORTE:
            saida.append(_destaque(f"MRR de {formatar(mrr)}, menos da metade da mediana do perfil "
                                   f"({formatar(mediana)})", "avaliar a ampliação do que já contrata", log2(1 / razao)))

    for linha, parte in list(linhas_ausentes.items())[:2]:
        nome = linha.rstrip(".")
        saida.append(_destaque(f"Não tem {nome}, que {formatar(parte)}% do perfil contrata",
                               f"apresentar {nome}", parte / 40))

    tickets = int(_numero(cliente, "tickets_12m"))
    if tickets == 0:
        peso = 1 if perfil["pct_com_ticket"] >= 60 else 0.3
        saida.append(_destaque(f"Nenhum ticket em 12 meses, enquanto {formatar(perfil['pct_com_ticket'])}% do perfil "
                               "abriu", "confirmar se o cliente conhece o canal de atendimento", peso))
    else:
        esperado, por_contrato = perfil["tickets_contrato"], _numero(cliente, "tickets_por_contrato")
        razao = por_contrato / esperado if esperado else 0
        if razao >= RAZAO_FORTE:
            saida.append(_destaque(
                f"{_plural(tickets, 'ticket', 'tickets')} em 12 meses, {formatar(por_contrato, 1)} por contrato, "
                f"{formatar(razao, 1)} vezes a mediana de quem abre ticket no perfil ({formatar(esperado, 1)})",
                "revisar os assuntos que se repetem", log2(razao) + 0.5))
        if tickets >= 10 and tipos:
            tipo, quantidade = max(tipos.items(), key=lambda item: item[1])
            tipo = TIPOS_DE_TICKET.get(tipo, tipo)
            if quantidade / tickets >= 0.9:
                saida.append(_destaque(f"{formatar(100 * quantidade / tickets)}% dos tickets são do tipo {tipo}",
                                       ACAO_POR_TIPO_DE_TICKET.get(tipo), 0.8))
    recentes, anteriores = int(_numero(cliente, "tickets_6m")), int(_numero(cliente, "tickets_6m_anteriores"))
    if recentes + anteriores >= 6 and (recentes >= RAZAO_FORTE * anteriores or anteriores >= RAZAO_FORTE * recentes):
        crescendo = recentes > anteriores
        saida.append(_destaque(f"Tickets: {formatar(recentes)} no último semestre contra {formatar(anteriores)} no "
                               "semestre anterior", "entender o aumento de chamados" if crescendo else None,
                               log2(max(recentes, anteriores) / max(min(recentes, anteriores), 1))))

    pendentes = _numero(cliente, "pct_contratos_suspensos_pendentes")
    if pendentes >= 0.3:
        saida.append(_destaque(f"{formatar(100 * pendentes)}% dos contratos vigentes estão suspensos ou pendentes",
                               "regularizar a situação dos contratos", 2 * pendentes))
    assinados = int(_numero(cliente, "contratos_assinados_12m"))
    meses_sem_assinar = _numero(cliente, "meses_desde_ultima_assinatura")
    if assinados >= 1:
        saida.append(_destaque(f"{_plural(assinados, 'contrato assinado', 'contratos assinados')} nos últimos 12 meses",
                               "acompanhar a implantação", min(0.5 + 0.1 * assinados, 1)))
    elif meses_sem_assinar >= 36:
        saida.append(_destaque(f"Sem contrato novo há {formatar(meses_sem_assinar)} meses",
                               "mapear necessidades novas", 0.5))
    propostas = int(_numero(cliente, "propostas_12m"))
    if propostas >= 1:
        saida.append(_destaque(f"{_plural(propostas, 'proposta enviada', 'propostas enviadas')} em 12 meses",
                               "retomar a conversa sobre as propostas", 0.6))

    anos, anos_do_perfil = cliente["tempo_casa_anos"], perfil["anos"]
    if anos_do_perfil and (anos >= RAZAO_FORTE * anos_do_perfil or anos <= anos_do_perfil / RAZAO_FORTE):
        novo = anos < anos_do_perfil
        saida.append(_destaque(f"{formatar(anos, 1)} anos de casa, contra {formatar(anos_do_perfil, 1)} em média no "
                               "perfil", "acompanhar o início do relacionamento" if novo else None,
                               0.6 * abs(log2(anos / anos_do_perfil)) if anos else 0.6))
    linhas, linhas_do_perfil = _numero(cliente, "linhas_vigentes"), perfil["linhas"]
    if linhas_do_perfil and linhas >= RAZAO_FORTE * linhas_do_perfil:
        saida.append(_destaque(f"{formatar(linhas)} linhas de receita, contra {formatar(linhas_do_perfil, 1)} em "
                               "média no perfil", None, 0.5 * log2(linhas / linhas_do_perfil)))
    return _ordenar(saida, LIMITE_CLIENTE)


def do_perfil(perfil: dict, todos: dict) -> list[dict]:
    """Compara o perfil com a base toda (``todos``)."""
    saida = []
    razao = perfil["pct_mrr"] / perfil["pct_clientes"]
    receita = f"{formatar(perfil['pct_mrr'])}% da receita recorrente com {formatar(perfil['pct_clientes'])}% dos clientes"
    if razao >= 1.5:
        saida.append(_destaque(receita, "priorizar acompanhamento individual", 1.5 * log2(razao)))
    elif razao <= 0.5:
        saida.append(_destaque(receita, "atender em escala, com comunicação padronizada", 1.5 * log2(1 / razao)))

    def contra_a_base(campo: str, rotulo: str, casas: int, minimo: float, acao_alta=None, acao_baixa=None):
        valor, base = perfil[campo], todos[campo]
        if not base:
            return
        razao = valor / base
        if razao >= minimo or razao <= 1 / minimo:
            saida.append(_destaque(f"{rotulo}: {formatar(valor, casas)}, contra {formatar(base, casas)} na base toda",
                                   acao_alta if razao > 1 else acao_baixa, abs(log2(razao))))

    contra_a_base("mrr_mediano", "MRR mediano", 0, RAZAO_FORTE)
    contra_a_base("anos", "Anos de casa em média", 1, 1.5)
    contra_a_base("linhas", "Linhas de receita por cliente", 1, 1.5)
    contra_a_base("tickets_contrato", "Tickets por contrato, mediana de quem abre ticket", 1, 1.5,
                  acao_alta="levantar o que gera tantos chamados por contrato")

    nome, parte = max(perfil["composicao"].items(), key=lambda item: item[1])
    if parte >= 80:
        saida.append(_destaque(f"{nome} é {formatar(parte)}% dos contratos", "testar a oferta de uma segunda linha", 1))
    com_ticket, na_base = perfil["pct_com_ticket"], todos["pct_com_ticket"]
    if abs(com_ticket - na_base) >= 15:
        saida.append(_destaque(f"{formatar(com_ticket)}% dos clientes abriram ticket em 12 meses, contra "
                               f"{formatar(na_base)}% na base toda",
                               "acompanhar os assuntos recorrentes do atendimento" if com_ticket > na_base
                               else "divulgar o canal de atendimento", abs(com_ticket - na_base) / 25))
    return _ordenar(saida, LIMITE_PERFIL)


def acoes(destaques: list[dict]) -> list[dict]:
    """Os destaques que têm ação, na ordem de peso, só com ``fato`` e ``acao``."""
    return [{"fato": d["fato"], "acao": d["acao"]} for d in destaques if d["acao"]][:LIMITE_ACOES]
