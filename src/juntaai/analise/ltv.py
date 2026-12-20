"""LTV simulado: receita recorrente projetada sob uma retenção anual suposta.

Os dados não têm data de cancelamento, então a retenção é premissa, a mesma para todos os clientes. O valor é
receita, sem margem nem taxa de desconto. Clientes sem MRR não têm LTV.
"""

CENARIOS = {"pessimista": 0.70, "base": 0.80, "otimista": 0.90}
MESES = 36


def fator(retencao_anual: float, meses: int = MESES) -> float:
    """Meses de receita esperados: soma da probabilidade de o cliente continuar em cada mês."""
    return sum(retencao_anual ** (m / 12) for m in range(1, meses + 1))


def projetar(mrr, retencao_anual: float, meses: int = MESES):
    return mrr * fator(retencao_anual, meses)
