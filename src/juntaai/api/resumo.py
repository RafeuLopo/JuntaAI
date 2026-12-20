"""Resumos em texto de clientes e perfis, montados por regras a partir dos números."""


def _comparar(valor, referencia) -> str:
    if valor > referencia * 1.2:
        return "acima"
    return "abaixo" if valor < referencia * 0.8 else "próximo"


def _numero(valor: float, casas: int = 0) -> str:
    return f"{valor:,.{casas}f}".replace(",", " ").replace(".", ",")


def do_cliente(cliente: dict, perfil: dict) -> str:
    frases = [f"{cliente['cliente_id']} é do perfil {cliente['perfil']}, com "
              f"{_numero(cliente['linhas_vigentes'])} linhas e {_numero(cliente['tempo_casa_anos'], 1)} anos de casa."]
    if cliente["mrr"] is None:
        frases.append("Não há MRR informado.")
    else:
        frases.append(f"Receita recorrente {_comparar(cliente['mrr'], perfil['mrr_mediano'])} da mediana do perfil.")
    frases.append(f"Abriu {_numero(cliente['tickets_12m'])} tickets em 12 meses.")
    if cliente["rel_nota_media"] is None:
        frases.append("Não respondeu a pesquisa relacional.")
    else:
        frases.append(f"Nota relacional média {_numero(cliente['rel_nota_media'], 1)}.")
    return " ".join(frases)


def do_perfil(nome: str, perfil: dict, todos: dict) -> str:
    composicao = sorted(perfil["composicao"].items(), key=lambda item: -item[1])
    principais = " e ".join(f"{n if n == 'SaaS' else n.lower()} ({_numero(v)}%)" for n, v in composicao[:2] if v >= 10)
    notas = []
    if perfil["pct_com_ticket"] > todos["pct_com_ticket"] * 1.1:
        notas.append("abre tickets mais que a média")
    elif perfil["pct_com_ticket"] < todos["pct_com_ticket"] * 0.9:
        notas.append("abre tickets menos que a média")
    if perfil["pct_resp_relacional"] < todos["pct_resp_relacional"] * 0.75:
        notas.append("responde pouco às pesquisas")
    frases = [
        f"{nome} reúne {_numero(perfil['pct_clientes'])}% dos clientes e {_numero(perfil['pct_mrr'])}% da receita "
        f"recorrente.",
        f"Em média são {_numero(perfil['linhas'], 1)} linhas e {_numero(perfil['anos'], 1)} anos de casa; "
        f"predominam {principais}.",
        f"{_numero(perfil['pct_com_ticket'])}% abriram ticket em 12 meses e a nota de suporte é "
        f"{_numero(perfil['nota_suporte'], 1)}.",
    ]
    if notas:
        frases.append(f"Em relação à base, {' e '.join(notas)}.")
    return " ".join(frases)
