"""Leitura de clientes e perfis redigida por um modelo de linguagem na API do Groq.

O modelo recebe uma ficha em texto com os valores já calculados e formatados, e os destaques escolhidos por
``juntaai.api.destaques``. Ele devolve só uma manchete e a leitura, em 2 ou 3 frases; as ações sugeridas vêm dos
destaques, por regra. A resposta é recusada quando:

- cita um número que não está na ficha, em algarismos ou por extenso;
- usa um termo de ``TERMOS_BARRADOS`` (assuntos que a análise não cobre) ou de ``TERMOS_INTERPRETATIVOS``
  (conclusões que a ficha não traz).

Depois de ``TENTATIVAS`` recusas, ou sem resposta do serviço, ``redigir`` devolve ``None`` e quem chama usa o resumo
por regra. A verificação não alcança conclusões erradas que não usem esses termos nem números.

Os dados da ficha são enviados à API do Groq. A chave fica na variável de ambiente ``GROQ_API_KEY`` e os modelos, em
ordem de preferência e separados por vírgula, em ``JUNTAAI_MODELO``. Cada modelo tem sua própria cota diária; quando um
a esgota, ou deixa de existir na conta, o pedido vai para o seguinte, e o modelo esgotado é pulado até o fim da espera
informada pelo serviço.
"""

import json
import os
import re
import time
from threading import local
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from juntaai.api.destaques import formatar

CHAVE = os.environ.get("GROQ_API_KEY")
MODELOS = [m.strip() for m in os.environ.get("JUNTAAI_MODELO", "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b")
          .split(",") if m.strip()]
ENDERECO = "https://api.groq.com/openai/v1/chat/completions"
TENTATIVAS = 3
ESPERA_SEGUNDOS = 60
# teto de tokens na saída; alguns modelos limitam os tokens de saída por minuto e reservam o máximo pedido
MAXIMO_DE_TOKENS = 800
# o serviço limita os pedidos por minuto; esperas de até este tamanho valem a pena antes de desistir
ESPERA_MAXIMA_DO_LIMITE = 15
# modelo -> instante (``time.monotonic``) em que o limite do serviço termina
_esgotados: dict[str, float] = {}
# modelo que respondeu ao último pedido de cada fio de execução
_uso = local()
TERMOS_BARRADOS = ["churn", "cancel", "evasão", "risco de saída", "satisf", "insatisf"]
TERMOS_INTERPRETATIVOS = ["indic", "demonstr", "sugere", "sugerindo", "revela", "reflet", "mostrando", "engajamento",
                          "fidelidade", "potencial", "ampliando", "consolidad", "r$"]
NUMEROS_POR_EXTENSO = re.compile(r"\b(dois|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|vinte|trinta|"
                                 r"cem|mil|milhão|milhões|metade|dobro|triplo)\b")

INSTRUCOES = """Você escreve em português do Brasil para a equipe comercial e de atendimento de uma empresa de software.
A ficha traz dados básicos e uma lista de destaques, do mais importante ao menos importante.
Um perfil é um grupo de clientes, não uma empresa. Na ficha de um cliente, escreva sobre esse cliente; "do perfil"
significa os outros clientes do mesmo perfil, e só serve de comparação.

Responda só com um JSON no formato {"manchete": "...", "leitura": "..."}:
- "manchete": até 12 palavras com o traço mais marcante do caso, sem ponto final;
- "leitura": 2 ou 3 frases curtas que desenvolvem os 2 ou 3 primeiros destaques, nessa ordem. Não liste o resto da
  ficha.

Regras:
- Use somente os fatos da ficha. Não acrescente causas, intenções nem conclusões.
- Descreva o que acontece; não interprete. Evite verbos como indicar, mostrar, demonstrar, sugerir e refletir, e
  adjetivos de valor como significativo ou consolidado.
- Escreva todos os números em algarismos, exatamente como estão na ficha e sem símbolo de moeda. Não calcule outros nem use "dobro",
  "metade" ou números por extenso.
- Quando o destaque for dado ausente (como MRR não informado), diga que o dado falta.
- Não recomende ações. Não fale em cancelamento, risco de saída nem satisfação.

Exemplo.
Ficha:
Perfil: Exemplo de perfil
Linhas de receita contratadas (2): LINHA A, LINHA B
Anos de casa: 7,5
MRR: 900; mediana do perfil: 300
Tickets em 12 meses: 30

Destaques, do mais importante ao menos:
- MRR de 900, 3,0 vezes a mediana do perfil (300)
- Não tem LINHA C, que 60% do perfil contrata
- 30 tickets em 12 meses, 10,0 por contrato, 2,5 vezes a mediana de quem abre ticket no perfil (4,0)
Resposta:
{"manchete": "MRR 3,0 vezes a mediana do perfil", "leitura": "O MRR de 900 é 3,0 vezes a mediana do perfil, que é 300. O cliente não tem a LINHA C, que 60% do perfil contrata. Abriu 30 tickets em 12 meses, 10,0 por contrato, contra a mediana de 4,0 de quem abre ticket no perfil."}"""

# sequências de algarismos com separadores decimais ou de milhar
NUMERO = re.compile(r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*")


def numeros(texto: str) -> set[str]:
    """Números do texto sem separador de milhar e sem casas decimais nulas."""
    sem_milhar = (re.sub(r"[ \u00a0.](?=\d{3}(?!\d))", "", n) for n in NUMERO.findall(texto))
    return {re.sub(r",0+$", "", n) for n in sem_milhar}


def _destaques(destaques: list[dict]) -> str:
    if not destaques:
        return "Destaques: nenhum fato foge do usual no perfil"
    return "Destaques, do mais importante ao menos:\n" + "\n".join(f"- {d['fato']}" for d in destaques)


def ficha_do_cliente(cliente: dict, perfil: dict, destaques: list[dict]) -> str:
    contratadas = sorted({c["linha"] for c in cliente["contratos"]})
    fatos = [
        f"Perfil: {cliente['perfil']}",
        f"Linhas de receita contratadas ({len(contratadas)}): {', '.join(contratadas)}",
        f"Anos de casa: {formatar(cliente['tempo_casa_anos'], 1)}",
    ]
    if cliente["mrr"] is not None:
        fatos.append(f"MRR: {formatar(cliente['mrr'])}; mediana do perfil: {formatar(perfil['mrr_mediano'])}")
        fatos.append(f"Receita projetada em 36 meses, simulação: {formatar(cliente['ltv'])}")
    fatos.append(f"Tickets em 12 meses: {formatar(cliente['tickets_12m'])}")
    return "\n".join([*fatos, "", _destaques(destaques)])


def ficha_do_perfil(nome: str, perfil: dict, destaques: list[dict]) -> str:
    composicao = "; ".join(f"{n}: {formatar(v)}%" for n, v in sorted(perfil["composicao"].items(), key=lambda i: -i[1]))
    return "\n".join([
        f"Perfil: {nome}",
        f"Parte dos clientes: {formatar(perfil['pct_clientes'])}%",
        f"Parte da receita recorrente: {formatar(perfil['pct_mrr'])}%",
        f"MRR mediano: {formatar(perfil['mrr_mediano'])}",
        f"Linhas de receita por cliente, em média: {formatar(perfil['linhas'], 1)}",
        f"Anos de casa, em média: {formatar(perfil['anos'], 1)}",
        f"Composição média dos contratos: {composicao}",
        "", _destaques(destaques)])


def problema_no_texto(texto: str, ficha: str) -> str | None:
    """Motivo para recusar um texto escrito a partir de ``ficha``, ou ``None`` se ele passa."""
    texto = texto.lower()
    da_ficha = ficha.lower()
    estranhos = numeros(texto) - numeros(ficha)
    if estranhos:
        return f"números fora da ficha: {', '.join(sorted(estranhos))}"
    por_extenso = set(NUMEROS_POR_EXTENSO.findall(texto)) - set(NUMEROS_POR_EXTENSO.findall(da_ficha))
    if por_extenso:
        return f"números escritos por extenso ({', '.join(sorted(por_extenso))}); use os algarismos da ficha"
    barrados = [t for t in TERMOS_BARRADOS if t in texto]
    if barrados:
        return f"termos não permitidos: {', '.join(barrados)}"
    interpretativos = [t for t in TERMOS_INTERPRETATIVOS if t in texto and t not in da_ficha]
    if interpretativos:
        return f"interpretação que a ficha não traz ({', '.join(interpretativos)}); descreva apenas os fatos"
    return None


def recusa(resposta: dict, ficha: str) -> str | None:
    """Motivo para recusar a manchete e a leitura, ou ``None`` se elas passam."""
    return problema_no_texto(f"{resposta['manchete']} {resposta['leitura']}", ficha)


def _chamar(modelo: str, mensagens: list[dict]) -> str:
    """Resposta de um modelo. Em limite curto de pedidos por minuto, espera e tenta de novo uma vez."""
    corpo = {"model": modelo, "messages": mensagens, "temperature": 0.2, "max_tokens": MAXIMO_DE_TOKENS,
             "response_format": {"type": "json_object"}}
    # o User-Agent padrão do urllib é recusado pela proteção contra robôs do serviço
    pedido = Request(ENDERECO, json.dumps(corpo).encode(),
                     {"Content-Type": "application/json", "Authorization": f"Bearer {CHAVE}", "User-Agent": "juntaai"})
    for tentativa in range(2):
        try:
            with urlopen(pedido, timeout=ESPERA_SEGUNDOS) as resposta:
                return json.load(resposta)["choices"][0]["message"]["content"]
        except HTTPError as erro:
            espera = float(erro.headers.get("retry-after") or ESPERA_MAXIMA_DO_LIMITE + 1)
            if erro.code != 429 or tentativa or espera > ESPERA_MAXIMA_DO_LIMITE:
                raise
            time.sleep(espera + 0.5)


def groq(mensagens: list[dict]) -> str:
    """Texto da resposta do primeiro modelo de ``MODELOS`` que atender.

    Levanta ``OSError`` sem chave, se todos os modelos estiverem no limite ou se o serviço falhar. O modelo que
    respondeu fica em ``modelo_usado()``.
    """
    if not CHAVE:
        raise OSError("GROQ_API_KEY não definida")
    ultimo_erro = None
    for modelo in MODELOS:
        if _esgotados.get(modelo, 0) > time.monotonic():
            continue
        try:
            texto = _chamar(modelo, mensagens)
        except HTTPError as erro:
            if erro.code not in (404, 429):
                raise
            # 404: o modelo não existe na conta; 429: limite de uso
            _esgotados[modelo] = time.monotonic() + float(erro.headers.get("retry-after") or 3600)
            ultimo_erro = erro
            continue
        _uso.modelo = modelo
        return texto
    raise ultimo_erro or OSError("todos os modelos estão no limite de uso")


def modelo_usado() -> str:
    """Modelo que respondeu ao último pedido feito neste fio de execução."""
    return getattr(_uso, "modelo", None) or MODELOS[0]


def pedir(mensagens: list[dict], validar, gerar=groq) -> dict | None:
    """Resposta em JSON aprovada por ``validar``, ou ``None``.

    ``validar`` recebe a resposta e devolve o motivo da recusa, ou ``None``. A cada recusa o modelo é chamado de novo,
    com o motivo, até ``TENTATIVAS``. ``gerar`` recebe as mensagens e devolve o texto da resposta.
    """
    for _ in range(TENTATIVAS):
        try:
            conteudo = gerar(mensagens)
        except OSError:
            return None
        try:
            resposta = json.loads(conteudo)
            motivo = validar(resposta)
        except (ValueError, KeyError, TypeError, AttributeError):
            motivo = "resposta fora do formato pedido"
        if motivo is None:
            return resposta
        mensagens = mensagens[:2] + [{"role": "assistant", "content": conteudo},
                                     {"role": "user", "content": f"Refaça. Problema: {motivo}."}]
    return None


def redigir(ficha: str, gerar=groq) -> dict | None:
    """``{"manchete", "texto", "origem"}`` aprovado na verificação, ou ``None``."""
    mensagens = [{"role": "system", "content": INSTRUCOES}, {"role": "user", "content": ficha}]
    _uso.modelo = None
    resposta = pedir(mensagens, lambda r: recusa(r, ficha), gerar)
    if resposta is None:
        return None
    return {"manchete": resposta["manchete"], "texto": resposta["leitura"], "origem": modelo_usado()}
