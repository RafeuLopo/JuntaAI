"""Testes da API. Requerem o banco carregado até a gold."""

import json

import pytest
from fastapi.testclient import TestClient

from juntaai.api.app import criar_app
from juntaai.api.repositorio import Repositorio
from juntaai.transformacao.silver import BANCO


def sem_modelo(mensagens):
    raise ConnectionRefusedError


@pytest.fixture(scope="module")
def repo():
    return Repositorio(BANCO)


@pytest.fixture(scope="module")
def api(repo):
    return TestClient(criar_app(repo, gerar=sem_modelo))


def test_lista_filtra_e_pagina(api):
    r = api.get("/api/clientes", params={"perfil": "Licença e manutenção", "mrr_min": 1000}).json()
    assert 0 < len(r["linhas"]) <= 50 <= r["total"]
    assert all(c["perfil"] == "Licença e manutenção" and c["mrr"] >= 1000 for c in r["linhas"])
    mrr = [c["mrr"] for c in r["linhas"]]
    assert mrr == sorted(mrr, reverse=True)


def test_exportacao_tem_todos_os_filtrados(api):
    total = api.get("/api/clientes", params={"uf": "SP"}).json()["total"]
    csv = api.get("/api/clientes.csv", params={"uf": "SP"}).content.decode("utf-8-sig")
    assert len(csv.strip().splitlines()) == total + 1


def test_ficha_e_resumo(api):
    codigo = api.get("/api/clientes").json()["linhas"][0]["cliente_id"]
    ficha = api.get(f"/api/clientes/{codigo.lower()}").json()
    assert ficha["cliente_id"] == codigo and ficha["contratos"] and len(ficha["tickets"]) <= 8
    assert codigo in api.get(f"/api/clientes/{codigo}/resumo").json()["texto"]
    assert api.get("/api/clientes/INEXISTENTE").status_code == 404


def test_classificar_a_contratacao_atual_devolve_o_perfil_do_cliente(api):
    for linha in api.get("/api/clientes").json()["linhas"][:20]:
        ficha = api.get(f"/api/clientes/{linha['cliente_id']}").json()
        contratos = [{**c, "linha": c["linha"]} for c in ficha["contratos"]]
        r = api.post("/api/classificar", json={"contratos": contratos, "anos": ficha["tempo_casa_anos"]}).json()
        assert r["perfil"] == ficha["perfil"], linha["cliente_id"]


def test_classificar_sem_contratos_e_recusado(api):
    assert api.post("/api/classificar", json={"contratos": [], "anos": 1}).status_code == 422


def test_fluxo_de_tickets_filtra_e_soma_as_etapas(api):
    todos = api.get("/api/tickets").json()
    problemas = api.get("/api/tickets", params={"tipo": "problem", "etapa": "Novo"}).json()
    assert sum(e["tickets"] for e in problemas["etapas"].values()) < sum(e["tickets"] for e in todos["etapas"].values())
    assert problemas["total"] == problemas["etapas"]["Novo"]["tickets"]
    assert all(t["tipo"] == "problem" and t["etapa"] == "Novo" for t in problemas["linhas"])
    assert all(t["etapa"] not in ("Resolvido", "Fechado") for t in todos["linhas"])


def test_cada_perfil_tem_resumo(api):
    perfis = api.get("/api/opcoes").json()["perfis"]
    assert len(perfis) == 6 and all(nome in p["resumo"] for nome, p in perfis.items())


def test_resumos_usam_o_modelo_e_recorrem_a_regra(api, repo):
    codigo = api.get("/api/clientes").json()["linhas"][0]["cliente_id"]
    assert api.get(f"/api/clientes/{codigo}/resumo").json()["origem"] == "regra"
    assert api.get("/api/perfis/Licença e manutenção/resumo").json()["origem"] == "regra"
    assert api.get("/api/perfis/inexistente/resumo").status_code == 404
    com_modelo = TestClient(criar_app(repo, gerar=lambda m: '{"manchete": "Titulo.", "leitura": "Texto."}'))
    assert com_modelo.get(f"/api/clientes/{codigo}/resumo").json()["texto"] == "Texto."
    assert com_modelo.get("/api/perfis/Licença e manutenção/resumo").json()["texto"] == "Texto."
    assert all(parte >= 20 for parte in repo.linhas_ausentes(repo.ficha(codigo)).values())


def test_simulacao_de_ltv(api):
    base = api.get("/api/ltv").json()
    maior = api.get("/api/ltv", params={"retencao": 0.9, "meses": 48}).json()
    assert len(base["perfis"]) == 6 and len(base["todos"]["anos"]) == 3 and len(maior["todos"]["anos"]) == 4
    assert maior["todos"]["total"] > base["todos"]["total"]
    assert api.get("/api/ltv", params={"retencao": 1.2}).status_code == 422
    assert api.get("/api/ltv", params={"meses": 0}).status_code == 422


def test_resumos_gerados_ficam_guardados(repo):
    chamadas = []

    def gerar(mensagens):
        chamadas.append(1)
        return '{"manchete": "Titulo.", "leitura": "Texto."}'

    api = TestClient(criar_app(repo, gerar=gerar))
    codigo = api.get("/api/clientes").json()["linhas"][0]["cliente_id"]
    for _ in range(3):
        assert api.get(f"/api/clientes/{codigo.lower()}/resumo").json()["texto"] == "Texto."
        assert api.get("/api/perfis/Licença e manutenção/resumo").json()["texto"] == "Texto."
    assert len(chamadas) == 2


def assistente_falso(respostas):
    """Modelo falso: responde à escolha da consulta com ``respostas[0]`` e à frase final com a frase dada."""
    chamadas = []

    def gerar(mensagens):
        chamadas.append(mensagens)
        if "Você escolhe a consulta" in mensagens[0]["content"]:
            return json.dumps(respostas["escolha"])
        return json.dumps({"resposta": respostas["frase"]})

    return gerar, chamadas


def test_assistente_responde_com_consulta_e_guarda_em_cache(repo):
    gerar, chamadas = assistente_falso({"escolha": {"consulta": "comparar_perfis", "parametros": {"metrica": "Receita"}},
                                        "frase": "Veja a tabela."})
    api = TestClient(criar_app(repo, gerar=gerar))
    r = api.post("/api/assistente", json={"pergunta": "Qual perfil tem mais receita?"}).json()
    assert r["resposta"] == "Veja a tabela." and len(r["tabela"]["linhas"]) == 6
    assert r["fatos"][0].startswith("Maior: ")
    assert len(chamadas) == 2
    assert api.post("/api/assistente", json={"pergunta": "QUAL perfil tem MAIS receita"}).json() == r
    assert len(chamadas) == 2
    mesma_consulta = api.post("/api/assistente", json={"pergunta": "ranking de receita por perfil"}).json()
    assert mesma_consulta == r and len(chamadas) == 3


def test_assistente_lista_clientes_com_filtros_e_numero_da_pergunta(repo):
    gerar, _ = assistente_falso({"escolha": {"consulta": "lista_clientes", "parametros": {
        "perfil": "licenca e manutencao", "uf": "sp", "mrr_min": "1000"}}, "frase": "Há clientes com MRR acima de 1000."})
    r = TestClient(criar_app(repo, gerar=gerar)).post(
        "/api/assistente", json={"pergunta": "clientes de SP em Licença e manutenção com MRR acima de 1000"}).json()
    assert r["resposta"] == "Há clientes com MRR acima de 1000."
    assert 0 < len(r["tabela"]["linhas"]) <= 10 and r["tabela"]["coluna_cliente"] == 0
    assert all(linha[1] == "Licença e manutenção" and linha[2] == "SP" for linha in r["tabela"]["linhas"])


def test_assistente_recusa_frase_com_numero_inventado_e_usa_o_titulo(repo):
    gerar, _ = assistente_falso({"escolha": {"consulta": "perfil", "parametros": {"perfil": "Concentrado em serviços"}},
                                 "frase": "São 777777 clientes."})
    r = TestClient(criar_app(repo, gerar=gerar)).post("/api/assistente", json={"pergunta": "fale do perfil"}).json()
    assert r["resposta"] == "Resultado da consulta: Perfil Concentrado em serviços." and r["tabela"]["linhas"]


def test_assistente_avisa_quando_nao_sabe_ou_o_parametro_nao_existe(repo):
    gerar, _ = assistente_falso({"escolha": {"consulta": None}, "frase": ""})
    r = TestClient(criar_app(repo, gerar=gerar)).post("/api/assistente", json={"pergunta": "o que acham do produto?"}).json()
    assert r["resposta"].startswith("Não sei responder isso") and r["tabela"] is None
    gerar, _ = assistente_falso({"escolha": {"consulta": "cliente", "parametros": {"codigo": "NAOEXISTE"}}, "frase": ""})
    r = TestClient(criar_app(repo, gerar=gerar)).post("/api/assistente", json={"pergunta": "o cliente NAOEXISTE"}).json()
    assert "Não encontrei o cliente" in r["resposta"]


def test_assistente_sem_servico_e_pergunta_invalida(api):
    r = api.post("/api/assistente", json={"pergunta": "qual perfil tem mais receita?"}).json()
    assert r["resposta"].startswith("Não consegui interpretar") and r["tabela"] is None
    assert api.post("/api/assistente", json={"pergunta": "x"}).status_code == 422
    assert api.post("/api/assistente", json={"pergunta": "a" * 301}).status_code == 422


def test_assistente_cobre_as_demais_consultas(repo):
    escolhas = [{"consulta": "cliente", "parametros": {"codigo": None}}, {"consulta": "tickets", "parametros": {
        "tipo": "duvida", "prioridade": "alta"}}, {"consulta": "ltv", "parametros": {"retencao": "90", "meses": 48}},
        {"consulta": "ltv", "parametros": {"perfil": "SaaS", "retencao": 10}}]
    codigo = repo.clientes.index[0]
    escolhas[0]["parametros"]["codigo"] = codigo.lower()
    resultados = []
    for escolha in escolhas:
        gerar, _ = assistente_falso({"escolha": escolha, "frase": "Pronto."})
        resultados.append(TestClient(criar_app(repo, gerar=gerar)).post(
            "/api/assistente", json={"pergunta": f"teste {len(resultados)}"}).json())
    assert resultados[0]["titulo"] == f"Cliente {codigo}" and resultados[0]["tabela"]["linhas"]
    assert resultados[1]["titulo"] == "Tickets por etapa"
    assert resultados[1]["fatos"][0] == "Filtros aplicados: tipo dúvida, prioridade Alta"
    assert resultados[2]["titulo"] == "LTV simulado" and len(resultados[2]["tabela"]["linhas"]) == 4
    assert "retenção" in resultados[3]["resposta"]
