"""Testes da comparação estatística entre perfis, com dados sintéticos."""

import numpy as np
import pandas as pd

from juntaai.analise import significancia as sg


def test_efeito_separa_diferenca_de_ruido():
    rng = np.random.default_rng(0)
    grupos = pd.Series(np.repeat(["a", "b", "c"], 500))
    iguais = pd.Series(rng.normal(size=1500))
    diferentes = iguais + grupos.map({"a": 0, "b": 3, "c": 6})
    assert sg.numerica(iguais, grupos)[1] < 0.01
    assert sg.numerica(diferentes, grupos)[1] > 0.7
    assert sg.categorica(diferentes > 3, grupos)[1] > 0.7


def test_holm_nao_reduz_valores_e_respeita_o_teto():
    p = pd.Series([0.04, 0.001, 0.9], index=["x", "y", "z"])
    ajustado = sg.holm(p)
    assert list(ajustado.index) == ["x", "y", "z"]
    assert (ajustado >= p).all() and (ajustado <= 1).all()


def test_pares_cobre_cada_combinacao_com_sinal_coerente():
    clientes = pd.DataFrame({"perfil": np.repeat(["menor", "maior", "meio"], [30, 20, 25])})
    for coluna in sg.NUMERICAS.values():
        clientes[coluna] = clientes.perfil.map({"menor": 1.0, "meio": 2.0, "maior": 3.0})
    r = sg.pares(clientes)
    assert len(r) == 3 * len(sg.NUMERICAS)
    linha = r[(r.a == "menor") & (r.b == "maior")].iloc[0]
    assert linha.delta == -1 and linha.p_bonferroni < 0.001
