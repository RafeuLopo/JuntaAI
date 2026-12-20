"""Testes do modelo de perfis e do LTV, sem o banco."""

import pandas as pd
import pytest

from juntaai.analise import ltv
from juntaai.modelo import perfis


def test_nomes_dos_perfis_nao_dependem_da_numeracao():
    medias = pd.DataFrame({
        "pct_servicos": [0.9, 0.0, 0.0, 0.4, 0.2, 0.1], "pct_saas": [0.0, 0.9, 0.1, 0.2, 0.6, 0.3],
        "pct_licenca_manutencao": [0.1, 0.0, 0.9, 0.3, 0.2, 0.5], "tempo_casa_anos": [11, 4, 10, 13, 2, 15]},
        index=[0, 1, 2, 3, 4, 5])
    nomes = perfis.nomear_perfis(medias)
    assert nomes == perfis.nomear_perfis(medias.iloc[::-1])
    assert nomes[4] == "Recente com várias linhas" and nomes[5] == "Carteira ampla e antiga"


def test_variaveis_de_uma_contratacao():
    contratos = [{"linha": "SAAS SERIE T", "servico": False, "qtd": 3},
                 {"linha": "SMS PRIME", "servico": True, "qtd": 1}]
    v = perfis.variaveis_de_contratos(contratos, anos=2)
    assert v["linhas_vigentes"] == 2 and v["tempo_casa_anos"] == 2
    assert v["pct_saas"] == 0.75 and v["pct_licenca_manutencao"] == 0.25 and v["pct_servicos"] == 0.25
    assert v["pct_cloud"] == v["pct_complementar"] == 0


def test_ltv_cresce_com_a_retencao_e_tem_o_prazo_como_teto():
    assert ltv.fator(1.0) == ltv.MESES
    fatores = [ltv.fator(r) for r in ltv.CENARIOS.values()]
    assert fatores == sorted(fatores) and fatores[-1] < ltv.MESES
    assert ltv.projetar(10, 1.0) == 360


def test_simulacao_soma_os_anos_e_os_perfis():
    clientes = pd.DataFrame({"perfil": ["a", "a", "b", "b"], "mrr": [10.0, 30.0, 100.0, None]})
    r = ltv.simular(clientes, 0.8, 30)
    assert ltv.fator_por_ano(1.0, 30) == [12, 12, 6]
    assert r["todos"]["total"] == pytest.approx(sum(r["todos"]["anos"]))
    assert r["todos"]["total"] == pytest.approx(sum(p["total"] for p in r["perfis"].values()))
    assert r["perfis"]["a"]["mediano"] == pytest.approx(ltv.projetar(20, 0.8, 30))
    assert (r["perfis"]["b"]["clientes"], r["perfis"]["b"]["sem_mrr"]) == (1, 1)
