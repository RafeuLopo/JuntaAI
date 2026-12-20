"""LTV simulado: receita recorrente projetada sob uma retenção anual suposta.

Os dados não têm data de cancelamento, então a retenção é premissa, a mesma para todos os clientes. O valor é
receita, sem margem nem taxa de desconto. Clientes sem MRR não têm LTV.
"""

CENARIOS = {"pessimista": 0.70, "base": 0.80, "otimista": 0.90}
MESES = 36


def fator(retencao_anual: float, meses: int = MESES) -> float:
    """Meses de receita esperados: soma da probabilidade de o cliente continuar em cada mês."""
    return sum(retencao_anual ** (m / 12) for m in range(1, meses + 1))


def fator_por_ano(retencao_anual: float, meses: int = MESES) -> list[float]:
    """``fator`` dividido por ano do prazo; o último ano pode ser incompleto."""
    return [sum(retencao_anual ** (m / 12) for m in range(inicio, min(inicio + 12, meses + 1)))
            for inicio in range(1, meses + 1, 12)]


def projetar(mrr, retencao_anual: float, meses: int = MESES):
    return mrr * fator(retencao_anual, meses)


def simular(clientes, retencao_anual: float, meses: int = MESES) -> dict:
    """Projeção para um grupo de clientes com as colunas ``perfil`` e ``mrr``.

    Devolve ``perfis`` e ``todos``, cada um com o número de clientes com e sem MRR, o MRR somado, a receita
    projetada (total e por ano) e a do cliente de MRR mediano.
    """
    meses_esperados = fator(retencao_anual, meses)
    anos = fator_por_ano(retencao_anual, meses)

    def resumir(grupo) -> dict:
        mrr = grupo.mrr.dropna()
        soma = float(mrr.sum())
        return {"clientes": len(mrr), "sem_mrr": len(grupo) - len(mrr), "mrr": soma,
                "total": soma * meses_esperados, "mediano": float(mrr.median()) * meses_esperados,
                "anos": [soma * parte for parte in anos]}

    return {"perfis": {nome: resumir(grupo) for nome, grupo in clientes.groupby("perfil")},
            "todos": resumir(clientes)}
