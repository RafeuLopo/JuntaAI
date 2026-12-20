"""API e página web da plataforma de clientes.

Uso, a partir da raiz do projeto, depois da gold e com ``PYTHONPATH=src``:
    python -m juntaai.api.app
A página fica em http://localhost:8765 e a documentação da API em http://localhost:8765/docs.
"""

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from juntaai.analise import indicadores, ltv
from juntaai.api import destaques, ia, resumo
from juntaai.api.assistente import TAMANHO_MAXIMO_DA_PERGUNTA, Assistente
from juntaai.api.cache import CacheComValidade
from juntaai.api.repositorio import Repositorio, limpar
from juntaai.transformacao.silver import BANCO

PAGINA = Path(__file__).resolve().parent / "web" / "index.html"
POR_PAGINA = 50


class Contrato(BaseModel):
    linha: str
    servico: bool
    qtd: int = Field(ge=0, le=10_000)


class Pergunta(BaseModel):
    pergunta: str = Field(min_length=2, max_length=TAMANHO_MAXIMO_DA_PERGUNTA)


class Contratacao(BaseModel):
    contratos: list[Contrato]
    anos: float = Field(ge=0, le=100)


def criar_app(repo: Repositorio, gerar=ia.groq) -> FastAPI:
    app = FastAPI(title="JuntaAI", description="Perfis de clientes")

    textos = CacheComValidade()
    assistente = Assistente(repo, gerar)

    def por_regra(texto: str) -> dict:
        return {"texto": texto, "origem": "regra"}

    def ficha_ou_404(codigo: str) -> dict:
        ficha = repo.ficha(codigo)
        if ficha is None:
            raise HTTPException(404, "cliente não encontrado")
        return ficha

    @app.get("/", include_in_schema=False)
    def pagina():
        return FileResponse(PAGINA)

    @app.get("/api/opcoes")
    def opcoes():
        return limpar(repo.opcoes())

    @app.get("/api/clientes")
    def clientes(perfil: str = "", uf: str = "", segmento: str = "", mrr_min: float | None = None, q: str = "",
                 ordem: str = "mrr", crescente: bool = False, pagina: int = 0):
        df = repo.filtrar(perfil, uf, segmento, mrr_min, q, ordem, crescente)
        inicio = POR_PAGINA * max(pagina, 0)
        return limpar({"total": len(df), "mrr": float(df.mrr.sum()),
                       "linhas": df.iloc[inicio:inicio + POR_PAGINA].reset_index().to_dict("records")})

    @app.get("/api/clientes.csv")
    def exportar(perfil: str = "", uf: str = "", segmento: str = "", mrr_min: float | None = None, q: str = "",
                 ordem: str = "mrr", crescente: bool = False):
        df = repo.filtrar(perfil, uf, segmento, mrr_min, q, ordem, crescente)
        return Response(df.to_csv().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="clientes.csv"'})

    @app.get("/api/clientes/{codigo}")
    def cliente(codigo: str):
        return ficha_ou_404(codigo)

    @app.get("/api/clientes/{codigo}/resumo")
    def resumo_do_cliente(codigo: str):
        ficha = ficha_ou_404(codigo)
        perfil = repo.agregados["perfis"][ficha["perfil"]]
        marcas = destaques.do_cliente(ficha, perfil, repo.tipos_de_ticket(ficha["cliente_id"]),
                                      repo.linhas_ausentes(ficha))
        chave = ("cliente", ficha["cliente_id"])
        texto = textos.obter(chave)
        if texto is None:
            texto = ia.redigir(ia.ficha_do_cliente(ficha, perfil, marcas), gerar)
            if texto:
                textos.guardar(chave, texto)
        return {**(texto or por_regra(resumo.do_cliente(ficha, perfil))), "implicacoes": destaques.acoes(marcas)}

    @app.get("/api/perfis/{nome}/resumo")
    def resumo_do_perfil(nome: str):
        perfil = repo.agregados["perfis"].get(nome)
        if perfil is None:
            raise HTTPException(404, "perfil não encontrado")
        todos = repo.agregados["todos"]
        marcas = destaques.do_perfil(perfil, todos)
        chave = ("perfil", nome)
        texto = textos.obter(chave)
        if texto is None:
            texto = ia.redigir(ia.ficha_do_perfil(nome, perfil, marcas), gerar)
            if texto:
                textos.guardar(chave, texto)
        return {**(texto or por_regra(resumo.do_perfil(nome, perfil, todos))), "implicacoes": destaques.acoes(marcas)}

    @app.get("/api/tickets")
    def tickets(perfil: str = "", tipo: str = "", prioridade: str = "", etapa: str = "", pagina: int = 0):
        df = repo.fluxo(perfil, tipo, prioridade)
        etapas = df.groupby("etapa").dias.agg(["size", "median"])
        lista = df[df.etapa == etapa] if etapa else df[df.etapa.isin(indicadores.ABERTAS)]
        inicio = POR_PAGINA * max(pagina, 0)
        colunas = ["ticket_id", "cliente_id", "data_criacao", "dias", "etapa", "tipo", "prioridade", "fila"]
        return limpar({
            "etapas": {e: {"tickets": int(l["size"]), "dias": float(l["median"])} for e, l in etapas.iterrows()},
            "total": len(lista), "linhas": lista[colunas].iloc[inicio:inicio + POR_PAGINA].to_dict("records")})

    @app.get("/api/ltv")
    def simular_ltv(retencao: float = Query(ltv.CENARIOS["base"], ge=0.3, le=1),
                    meses: int = Query(ltv.MESES, ge=1, le=120)):
        return limpar(ltv.simular(repo.clientes, retencao, meses))

    @app.post("/api/assistente")
    def perguntar(pergunta: Pergunta):
        return limpar(assistente.responder(pergunta.pergunta))

    @app.post("/api/classificar")
    def classificar(contratacao: Contratacao):
        contratos = [c.model_dump() for c in contratacao.contratos if c.qtd > 0]
        if not contratos:
            raise HTTPException(422, "informe ao menos um contrato")
        return limpar(repo.modelo.classificar(contratos, contratacao.anos))

    return app


def main() -> None:
    uvicorn.run(criar_app(Repositorio(BANCO)), host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
