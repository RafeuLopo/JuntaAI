"""Testes da verificação dos textos gerados, sem chamar o serviço."""

import json
from urllib.error import HTTPError

from juntaai.api import destaques, ia

FICHA = "MRR: 1.400 (mediana do perfil: 77)\nAnos de casa: 3,0\nTickets em 12 meses: 5"


def resposta(leitura):
    return json.dumps({"manchete": "Manchete.", "leitura": leitura})


def test_numeros_ignoram_separador_de_milhar_e_decimal_nulo():
    assert ia.numeros("1.400, 1 400 e 3,0 em 12 meses") == {"1400", "3", "12"}
    assert ia.numeros("3.2") == {"3.2"}


def test_recusa_numero_ausente_e_termo_barrado():
    assert ia.recusa(json.loads(resposta("MRR de 1400 há 3 anos.")), FICHA) is None
    assert "18" in ia.recusa(json.loads(resposta("O MRR é 18 vezes a mediana.")), FICHA)
    assert "churn" in ia.recusa(json.loads(resposta("Há risco de churn.")), FICHA)


def test_redigir_refaz_ate_passar_e_desiste_no_limite():
    respostas = iter([resposta("São 99 tickets."), "isto não é JSON", resposta("São 5 tickets.")])
    assert ia.redigir(FICHA, lambda m: next(respostas))["texto"] == "São 5 tickets."
    chamadas = []
    assert ia.redigir(FICHA, lambda m: chamadas.append(m) or resposta("99")) is None
    assert len(chamadas) == ia.TENTATIVAS


def test_destaques_do_cliente_ordenam_por_peso_e_respeitam_o_limite():
    cliente = {"mrr": 1000.0, "tickets_12m": 0, "tempo_casa_anos": 3.0, "linhas_vigentes": 1,
               "contratos_assinados_12m": 1, "propostas_12m": 2, "pct_contratos_suspensos_pendentes": 0.5}
    perfil = {"mrr_mediano": 100.0, "tickets_contrato": 4.0, "pct_com_ticket": 80.0, "anos": 3.0, "linhas": 1.0}
    itens = destaques.do_cliente(cliente, perfil, {}, {"CLOUD.": 51.0, "SAAS": 30.0})
    assert len(itens) == destaques.LIMITE_CLIENTE
    assert [i["peso"] for i in itens] == sorted((i["peso"] for i in itens), reverse=True)
    assert itens[0]["fato"] == "MRR de 1.000, 10,0 vezes a mediana do perfil (100)"
    assert "apresentar CLOUD" in [i["acao"] for i in itens]
    assert len(destaques.acoes(itens)) == destaques.LIMITE_ACOES


def test_destaques_de_cliente_sem_mrr_e_com_muitos_tickets_do_mesmo_tipo():
    cliente = {"mrr": None, "tickets_12m": 40, "tickets_por_contrato": 20.0, "tempo_casa_anos": 3.0,
               "linhas_vigentes": 1}
    perfil = {"mrr_mediano": 100.0, "tickets_contrato": 4.0, "pct_com_ticket": 80.0, "anos": 3.0, "linhas": 1.0}
    fatos = [i["fato"] for i in destaques.do_cliente(cliente, perfil, {"question": 38, "task": 2}, {})]
    assert fatos[0] == "MRR não informado"
    assert any("5,0 vezes a mediana" in f for f in fatos) and any("95% dos tickets são do tipo dúvida" in f for f in fatos)


def test_destaques_do_perfil_comparam_com_a_base():
    perfil = {"pct_mrr": 30.0, "pct_clientes": 10.0, "mrr_mediano": 400.0, "anos": 3.0, "linhas": 2.0,
              "tickets_contrato": 4.0, "pct_com_ticket": 30.0, "composicao": {"SaaS": 90.0, "Cloud": 5.0}}
    base = {"mrr_mediano": 100.0, "anos": 3.0, "linhas": 2.0, "tickets_contrato": 4.0, "pct_com_ticket": 70.0}
    acoes = [i["acao"] for i in destaques.do_perfil(perfil, base)]
    assert "priorizar acompanhamento individual" in acoes and "divulgar o canal de atendimento" in acoes


def test_recusa_numero_por_extenso_e_interpretacao():
    por_extenso = json.loads(resposta("Assinou quatro contratos."))
    assert "quatro" in ia.recusa(por_extenso, FICHA)
    assert ia.recusa(json.loads(resposta("Tem 5 tickets, o que indica dúvidas.")), FICHA).startswith("interpretação")
    assert ia.recusa(json.loads(resposta("Tem 5 tickets.")), FICHA) is None
    assert ia.recusa(json.loads(resposta("Tem 5 tickets.")), FICHA + "\nmenos da metade") is None
    assert "metade" in ia.recusa(json.loads(resposta("Tem metade de 5 tickets.")), FICHA)


def test_sem_chave_o_modelo_nao_e_chamado(monkeypatch):
    monkeypatch.setattr(ia, "CHAVE", None)
    assert ia.redigir(FICHA) is None


def erro_de_limite(espera):
    return HTTPError("https://exemplo", 429, "limite", {"retry-after": str(espera)}, None)


def test_groq_passa_ao_proximo_modelo_e_pula_o_esgotado(monkeypatch):
    chamadas = []

    def chamar(modelo, mensagens):
        chamadas.append(modelo)
        if modelo == "a":
            raise erro_de_limite(3600)
        return resposta("Tem 5 tickets.")

    monkeypatch.setattr(ia, "CHAVE", "chave")
    monkeypatch.setattr(ia, "MODELOS", ["a", "b"])
    monkeypatch.setattr(ia, "_esgotados", {})
    monkeypatch.setattr(ia, "_chamar", chamar)
    assert ia.redigir(FICHA)["origem"] == "b"
    assert ia.redigir(FICHA)["origem"] == "b"
    assert chamadas == ["a", "b", "b"]


def test_groq_levanta_erro_quando_todos_os_modelos_estao_no_limite(monkeypatch):
    monkeypatch.setattr(ia, "CHAVE", "chave")
    monkeypatch.setattr(ia, "MODELOS", ["a", "b"])
    monkeypatch.setattr(ia, "_esgotados", {})
    monkeypatch.setattr(ia, "_chamar", lambda modelo, mensagens: (_ for _ in ()).throw(erro_de_limite(60)))
    assert ia.redigir(FICHA) is None
    assert ia.redigir(FICHA) is None
