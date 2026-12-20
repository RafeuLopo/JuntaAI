"""Gera o relatório do Power BI como projeto (PBIP), com quatro páginas sobre os perfis de clientes.

- **Jornada do Cliente:** os indicadores de um perfil, ou da base toda. Visuais e formatação vêm de
  ``legacy/PBI_Challenge_TOTVS.pbix``, com a seleção de perfil em uma faixa no topo.
- **Perfis lado a lado:** composição, relacionamento e notas por etapa dos seis perfis.
- **Fluxo de tickets:** contagem por etapa do atendimento, com filtros por perfil, tipo e prioridade.
- **LTV simulado:** receita projetada por perfil nos cenários de retenção.

Uso, a partir da raiz do projeto, depois da gold e com ``PYTHONPATH=src``:
    python -m juntaai.powerbi.gerar
Depois, abrir ``data/powerbi/JuntaAI.pbip`` no Power BI Desktop e clicar em Atualizar. A geração substitui a
pasta inteira, incluindo o que tiver sido salvo pelo Power BI.
"""

import json
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import duckdb

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from juntaai.analise import indicadores, ltv
from juntaai.transformacao.silver import BANCO, RAIZ

SAIDA = RAIZ / "data" / "powerbi"
CSV = SAIDA / "csv"
RELATORIO, MODELO = SAIDA / "JuntaAI.Report", SAIDA / "JuntaAI.SemanticModel"
ORIGEM = RAIZ / "legacy" / "PBI_Challenge_TOTVS.pbix"
NAVY, TURQUESA, TEXTO = "#002A3C", "#99F3ED", "#2a3142"


def tabela_fluxo(tickets: pd.DataFrame) -> pd.DataFrame:
    """Contagem de tickets por perfil, etapa, tipo, prioridade e idade, com a posição de ordenação."""
    df = tickets.groupby(["perfil", "etapa", "tipo", "prioridade", "idade"]).size().rename("qtd").reset_index()
    df["ordem_etapa"] = df.etapa.map({e: i for i, e in enumerate(indicadores.ETAPAS.values())})
    df["ordem_idade"] = df.idade.map({e: i for i, e in enumerate(indicadores.IDADES)})
    return df


def tabelas(a: dict, tickets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    perfil, tipos, notas, cenarios = [], [], [], []
    for nome, r in a["perfis"].items():
        perfil.append({"perfil": nome, **{k: v for k, v in r.items() if isinstance(v, (int, float))},
                       **{f"comp_{i}": v for i, v in enumerate(r["composicao"].values())},
                       "ltv": r["ltv"]["base"]})
        cenarios += [{"perfil": nome, "cenario": f"retenção de {a['cenarios'][c]:.0%}", "ltv": v}
                     for c, v in r["ltv"].items()]
        tipos += [{"perfil": nome, "tipo": t, "qtd": q} for t, q in r["tipos"].items()]
        notas += [{"perfil": nome, "etapa": e, "soma": v["nota"] * v["clientes"], "clientes": v["clientes"]}
                  for e, v in r["notas"].items()]
    return {"Perfil": pd.DataFrame(perfil), "Tipos": pd.DataFrame(tipos), "Fluxo": tabela_fluxo(tickets),
            "Notas": pd.DataFrame(notas), "Cenarios": pd.DataFrame(cenarios)}


# nome da medida -> (tabela, expressão DAX, formato)
def media(coluna: str) -> str:
    """Média dos perfis selecionados ponderada pelo número de clientes."""
    return f"DIVIDE(SUMX(Perfil, Perfil[{coluna}] * Perfil[clientes]), SUM(Perfil[clientes]))"


COMPOSICAO_BI = ["SaaS", "Licença e manutenção", "Cloud", "Serviços", "Complementar"]

MEDIDAS = {
    "MRR mensal": ("Perfil", "SUM(Perfil[mrr])", "#,0"),
    "Contratos vigentes": ("Perfil", "SUM(Perfil[valor_vigente])", "#,0"),
    "Contratações 12 meses": ("Perfil", "SUM(Perfil[contratacoes_12m])", "#,0"),
    "Linhas por cliente": ("Perfil", media("linhas"), "0.0"),
    "Nota relacional": ("Perfil", media("nota_relacional"), "0.00"),
    "Tickets por contrato": ("Perfil", media("tickets_contrato"), "0.0"),
    "LTV simulado": ("Perfil", "SUM(Perfil[ltv])", "#,0"),
    "Tickets abertos": ("Perfil", "SUM(Perfil[tickets_abertos])", "#,0"),
    "Tickets resolvidos": ("Perfil", media("pct_resolvidos") + " / 100", "0.0%"),
    "Dias até atualização": ("Perfil", media("dias_atualizacao"), "0"),
    "Clientes no perfil": ("Perfil", "SUM(Perfil[clientes])", "#,0"),
    "Parte dos clientes": ("Perfil", "SUM(Perfil[pct_clientes]) / 100", "0.0%"),
    "Parte do MRR": ("Perfil", "SUM(Perfil[pct_mrr]) / 100", "0.0%"),
    "Tickets por tipo": ("Tipos", "SUM(Tipos[qtd])", "#,0"),
    "Tickets no fluxo": ("Fluxo", "SUM(Fluxo[qtd])", "#,0"),
    "Tickets em andamento e resolvidos": ("Fluxo", 'CALCULATE(SUM(Fluxo[qtd]), Fluxo[etapa] <> "Fechado")', "#,0"),
    "Tickets em aberto": ("Fluxo",
        'CALCULATE(SUM(Fluxo[qtd]), NOT Fluxo[etapa] IN {"Resolvido", "Fechado"})', "#,0"),
    **{f"Etapa: {e}": ("Fluxo", f'CALCULATE(SUM(Fluxo[qtd]), Fluxo[etapa] = "{e}") + 0', "#,0")
       for e in indicadores.ETAPAS.values()},
    "Nota média": ("Notas", "DIVIDE(SUM(Notas[soma]), SUM(Notas[clientes]))", "0.00"),
    "Clientes que responderam": ("Notas", "SUM(Notas[clientes])", "#,0"),
    "LTV por cenário": ("Cenarios", "SUM(Cenarios[ltv])", "#,0"),
    "MRR mediano": ("Perfil", media("mrr_mediano"), "#,0"),
    "Anos de casa": ("Perfil", media("anos"), "0.0"),
    "Com ticket": ("Perfil", media("pct_com_ticket") + " / 100", "0%"),
    "Responde suporte": ("Perfil", media("pct_resp_suporte") + " / 100", "0%"),
    "Nota de suporte": ("Perfil", media("nota_suporte"), "0.00"),
    "Responde relacional": ("Perfil", media("pct_resp_relacional") + " / 100", "0%"),
    **{nome: ("Perfil", media(f"comp_{i}") + " / 100", "0%") for i, nome in enumerate(COMPOSICAO_BI)},
}

# posição do visual no relatório antigo -> (categoria, medida, título)
TROCAS = {
    0: ("Perfil.perfil", None, None),
    1: (None, "MRR mensal", "MRR mensal"),
    2: ("Tipos.tipo", "Tickets por tipo", None),
    3: (None, "Contratos vigentes", "Valor dos contratos vigentes"),
    4: (None, "Contratações 12 meses", "Contratações em 12 meses"),
    5: (None, "Nota relacional", "Nota relacional"),
    6: (None, "Dias até atualização", "Dias até atualização"),
    7: (None, "Linhas por cliente", "Linhas por cliente"),
    8: (None, "Tickets por contrato", "Tickets por contrato"),
    9: (None, "Tickets abertos", "Tickets abertos"),
    10: (None, "Tickets resolvidos", "% de tickets resolvidos"),
    12: ("Notas.etapa", "Nota média", None),
    13: (None, "Parte do MRR", "% do MRR"),
    15: (None, "Clientes no perfil", "Clientes no perfil"),
    16: (None, "Parte dos clientes", "% dos clientes"),
    17: ("Fluxo.etapa", "Tickets em andamento e resolvidos", None),
    20: (None, "LTV simulado", "LTV"),
}
MANTIDOS = {18, 19}  # forma e texto do destaque central

# posição (x, y, largura, altura), nas coordenadas do desenho antigo, dos visuais que mudam de tamanho
AJUSTES = {5: (191, 391, 298, 125), 8: (507, 391, 338, 125), 9: (1091, 91, 255, 105), 10: (1363, 91, 255, 105),
           6: (1635, 91, 255, 105), 19: (855, 125, 224, 72)}
FAIXA_PERFIS = {"x": 20, "y": 80, "width": 1880, "height": 82}


def mover(x: float, y: float) -> tuple[float, float]:
    """Do desenho antigo (conteúdo em x 180-1900, y 80-1070) para a área abaixo da faixa de perfis."""
    return 20 + (x - 180) * 1880 / 1720, 172 + (y - 80) * 900 / 990


def literal(texto: str) -> dict:
    return {"expr": {"Literal": {"Value": "'" + texto.replace("'", "''") + "'"}}}


def trocar(visual: dict, categoria: str | None, medida: str | None, titulo: str | None) -> dict:
    config = json.loads(visual["config"])
    unico = config["singleVisual"]
    antigas = [p["queryRef"] for v in unico["projections"].values() for p in v]
    fontes, selecao, novas = {}, [], []

    def fonte(tabela):
        return fontes.setdefault(tabela, {"Name": tabela[0].lower() + str(len(fontes)), "Entity": tabela, "Type": 0})

    if categoria:
        tabela, coluna = categoria.split(".")
        selecao.append({"Column": {"Expression": {"SourceRef": {"Source": fonte(tabela)["Name"]}},
                                   "Property": coluna}, "Name": categoria, "NativeReferenceName": coluna})
        novas.append(categoria)
    if medida:
        tabela = MEDIDAS[medida][0]
        ref = f"{tabela}.{medida}"
        selecao.append({"Measure": {"Expression": {"SourceRef": {"Source": fonte(tabela)["Name"]}},
                                    "Property": medida}, "Name": ref, "NativeReferenceName": medida})
        novas.append(ref)

    iterador = iter(novas)
    for papel in unico["projections"].values():
        for item in papel:
            item["queryRef"] = next(iterador)
    unico["prototypeQuery"] = {"Version": 2, "From": list(fontes.values()), "Select": selecao}
    for chave in ("columnProperties", "syncGroup", "hasDefaultSort"):
        unico.pop(chave, None)
    unico.get("objects", {}).pop("general", None)
    texto = json.dumps(unico.get("objects", {}), ensure_ascii=False)
    for antiga, nova in zip(antigas, novas):
        texto = texto.replace(antiga, nova)
    unico["objects"] = json.loads(texto)
    if unico["visualType"] == "advancedSlicerVisual":
        # orientação: 0 grade, 1 vertical, 2 horizontal
        unico["objects"]["layout"] = [{"properties": {
            "orientation": {"expr": {"Literal": {"Value": "2D"}}},
            "maxTiles": {"expr": {"Literal": {"Value": "6L"}}},
            "cellPadding": {"expr": {"Literal": {"Value": "8L"}}}}}]
        unico["objects"]["value"][0]["properties"]["fontSize"] = {"expr": {"Literal": {"Value": "15D"}}}
        unico["objects"]["selection"] = [{"properties": {
            "singleSelect": {"expr": {"Literal": {"Value": "true"}}},
            "strictSingleSelect": {"expr": {"Literal": {"Value": "false"}}}}}]
    if categoria == "Notas.etapa":
        unico["objects"]["dataPoint"] = [{"properties": {"fill": {"solid": {"color": literal("#99F3ED")}}}}]
    if medida in ("MRR mensal", "Contratos vigentes", "Contratações 12 meses", "LTV simulado"):
        unico["objects"]["labels"][0]["properties"]["labelPrecision"] = {"expr": {"Literal": {"Value": "2L"}}}
    if titulo and unico.get("vcObjects", {}).get("title"):
        unico["vcObjects"]["title"][0]["properties"]["text"] = literal(titulo)
    return config


def visuais(layout: dict) -> list[dict]:
    saida = []
    for i, visual in enumerate(layout["sections"][0]["visualContainers"]):
        if i in TROCAS:
            config = json.dumps(trocar(visual, *TROCAS[i]), ensure_ascii=False)
        elif i in MANTIDOS:
            destaque = json.loads(visual["config"])
            unico = destaque["singleVisual"]
            if unico["visualType"] == "textbox":
                estilo = {"fontWeight": "bold", "fontSize": "15pt", "color": "#00e9c6"}
                unico["objects"]["general"][0]["properties"]["paragraphs"] = [
                    {"textRuns": [{"value": texto, "textStyle": estilo}], "horizontalTextAlignment": "center"}
                    for texto in ("LTV simulado", "36 meses")]
            config = json.dumps(destaque, ensure_ascii=False)
        else:
            continue
        caixa = {k: visual[k] for k in ("x", "y", "z", "width", "height")}
        if i in AJUSTES:
            caixa.update(zip(("x", "y", "width", "height"), AJUSTES[i]))
        if i == 0:
            caixa.update(FAIXA_PERFIS)
        else:
            x, y = mover(caixa["x"], caixa["y"])
            direita, baixo = mover(caixa["x"] + caixa["width"], caixa["y"] + caixa["height"])
            caixa.update(x=x, y=y, width=direita - x, height=baixo - y)
        # o Power BI usa a posição repetida dentro da configuração do visual
        interno = json.loads(config)
        for disposicao in interno.get("layouts", []):
            disposicao["position"].update(caixa)
        saida.append({**caixa, "config": json.dumps(interno, ensure_ascii=False), "filters": "[]"})
    return saida


def fundo(imagem: bytes) -> Image.Image:
    """Mantém o cabeçalho da imagem antiga e redesenha as caixas nas novas posições."""
    img = Image.open(BytesIO(imagem)).convert("RGB")
    d = ImageDraw.Draw(img)
    cor = img.getpixel((400, 400))
    d.rectangle([0, 72, img.width, img.height], fill=cor)
    fonte = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 24)
    for x0, y0, x1, y1, titulo in [(189, 542, 1062, 1062, "Nota Média Por Etapa"),
                                   (1091, 211, 1890, 539, "Quantidade de Ticket por Tipo"),
                                   (1091, 552, 1890, 880, "Tickets por etapa, sem os fechados"),
                                   (1091, 902, 1890, 1061, "")]:
        canto, oposto = mover(x0, y0), mover(x1, y1)
        d.rounded_rectangle([*canto, *oposto], radius=4, fill="white", outline=None if titulo else "#2ab4bf")
        d.text((canto[0] + 18, canto[1] + 12), titulo, font=fonte, fill="#2a3142")
    return img


def modelo(dfs: dict[str, pd.DataFrame]) -> dict:
    lista = []
    for nome, df in dfs.items():
        colunas, tipos = [], []
        for c in df:
            numero = pd.api.types.is_numeric_dtype(df[c])
            colunas.append({"name": c, "dataType": "double" if numero else "string", "sourceColumn": c,
                            "summarizeBy": "sum" if numero else "none"})
            tipos.append(f'{{"{c}", {"type number" if numero else "type text"}}}')
        caminho = str(CSV / f"{nome}.csv")
        m = ["let",
             f'    Origem = Csv.Document(File.Contents("{caminho}"), [Delimiter=",", Encoding=65001, '
             "QuoteStyle=QuoteStyle.Csv]),",
             "    Cabecalho = Table.PromoteHeaders(Origem, [PromoteAllScalars=true]),",
             f'    Tipos = Table.TransformColumnTypes(Cabecalho, {{{", ".join(tipos)}}}, "en-US")',
             "in", "    Tipos"]
        for coluna in colunas:
            ordem = {("Fluxo", "etapa"): "ordem_etapa", ("Fluxo", "idade"): "ordem_idade"}.get((nome, coluna["name"]))
            if ordem:
                coluna["sortByColumn"] = ordem
        tabela = {"name": nome, "columns": colunas,
                  "partitions": [{"name": nome, "mode": "import", "source": {"type": "m", "expression": m}}]}
        medidas = [{"name": k, "expression": e, "formatString": f} for k, (t, e, f) in MEDIDAS.items() if t == nome]
        if medidas:
            tabela["measures"] = medidas
        lista.append(tabela)
    relacoes = [{"name": f"perfil_{t}", "fromTable": t, "fromColumn": "perfil", "toTable": "Perfil",
                 "toColumn": "perfil"} for t in dfs if t != "Perfil"]
    return {"compatibilityLevel": 1550, "model": {
        "culture": "pt-BR", "defaultPowerBIDataSourceVersion": "powerBI_V3", "sourceQueryCulture": "en-US",
        "tables": lista, "relationships": relacoes}}


def visual(nome: str, tipo: str, caixa: tuple, papeis: dict, titulo: str, objetos: dict | None = None) -> dict:
    """Visual novo. ``papeis``: nome do papel -> colunas (``Tabela.coluna``) e medidas."""
    fontes, selecao, projecoes = {}, [], {}
    for papel, campos in papeis.items():
        for campo in campos:
            eh_medida = campo in MEDIDAS
            tabela, propriedade = (MEDIDAS[campo][0], campo) if eh_medida else campo.split(".")
            fonte = fontes.setdefault(tabela, {"Name": f"t{len(fontes)}", "Entity": tabela, "Type": 0})
            ref = f"{tabela}.{propriedade}"
            selecao.append({"Measure" if eh_medida else "Column": {
                "Expression": {"SourceRef": {"Source": fonte["Name"]}}, "Property": propriedade},
                "Name": ref, "NativeReferenceName": propriedade})
            projecoes.setdefault(papel, []).append({"queryRef": ref})
    x, y, largura, altura = caixa
    posicao = {"x": x, "y": y, "z": 0, "width": largura, "height": altura}
    config = {"name": nome, "layouts": [{"id": 0, "position": posicao}], "singleVisual": {
        "visualType": tipo, "projections": projecoes, "drillFilterOtherVisuals": True,
        "prototypeQuery": {"Version": 2, "From": list(fontes.values()), "Select": selecao},
        "objects": objetos or {},
        "vcObjects": {"title": [{"properties": {
            "show": {"expr": {"Literal": {"Value": "true"}}}, "text": literal(titulo),
            "fontSize": {"expr": {"Literal": {"Value": "16D"}}},
            "fontColor": {"solid": {"color": literal(NAVY)}}}}],
            "background": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}},
                                           "color": {"solid": {"color": literal("#FFFFFF")}}}}]}}}
    return {**posicao, "config": json.dumps(config, ensure_ascii=False), "filters": "[]"}


def fonte_maior(*objetos: str) -> dict:
    tamanho = {"expr": {"Literal": {"Value": "13D"}}}
    return {nome: [{"properties": {"fontSize": tamanho}}] for nome in objetos}


def paginas_novas() -> list[tuple[str, str, list[dict]]]:
    """(identificador, título, visuais) das páginas que não existem no relatório antigo."""
    tabela = fonte_maior("columnHeaders", "values")
    cores = {"labels": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}}}]}
    lado_a_lado = [
        visual("composicao", "hundredPercentStackedBarChart", (20, 90, 1100, 340), {
            "Category": ["Perfil.perfil"], "Y": COMPOSICAO_BI}, "Composição dos contratos", cores),
        visual("peso", "clusteredBarChart", (1140, 90, 760, 340), {
            "Category": ["Perfil.perfil"], "Y": ["Parte dos clientes", "Parte do MRR"]},
            "Parte dos clientes e do MRR", cores),
        visual("participacao", "clusteredColumnChart", (20, 445, 1100, 300), {
            "Category": ["Perfil.perfil"], "Y": ["Com ticket", "Responde suporte", "Responde relacional"]},
            "Quem abre ticket e quem responde", cores),
        visual("porcontrato", "clusteredBarChart", (1140, 445, 760, 300), {
            "Category": ["Perfil.perfil"], "Y": ["Tickets por contrato"]}, "Tickets por contrato", cores),
        visual("etapas", "clusteredColumnChart", (20, 760, 1880, 305), {
            "Category": ["Notas.etapa"], "Series": ["Notas.perfil"], "Y": ["Nota média"],
            "Tooltips": ["Clientes que responderam"]}, "Nota por etapa (média por cliente)", cores),
    ]
    filtros = [visual(f"filtro_{campo}", "slicer", (20 + i * 630, 85, 610, 90), {"Values": [f"{tabela_}.{campo}"]},
                      titulo, {"data": [{"properties": {"mode": literal("Dropdown")}}]})
               for i, (tabela_, campo, titulo) in enumerate(
                   [("Perfil", "perfil", "Perfil"), ("Fluxo", "tipo", "Tipo"), ("Fluxo", "prioridade", "Prioridade")])]
    cartoes = [visual(f"etapa_{i}", "card", (20 + i * 315, 195, 300, 170), {"Values": [f"Etapa: {e}"]}, e)
               for i, e in enumerate(indicadores.ETAPAS.values())]
    fluxo = filtros + cartoes + [
        visual("idade", "clusteredColumnChart", (20, 385, 930, 670), {
            "Category": ["Fluxo.idade"], "Y": ["Tickets em aberto"]}, "Há quanto tempo os abertos foram criados", cores),
        visual("tipo", "clusteredBarChart", (970, 385, 930, 325), {
            "Category": ["Fluxo.tipo"], "Y": ["Tickets em aberto"]}, "Abertos por tipo", cores),
        visual("prioridade", "clusteredBarChart", (970, 730, 930, 325), {
            "Category": ["Fluxo.prioridade"], "Y": ["Tickets em aberto"]}, "Abertos por prioridade", cores),
    ]
    rotulos = {"labels": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}}}]}
    premissa = ("Receita recorrente projetada por 36 meses, sem margem nem desconto. A retenção anual é "
                "premissa, igual para todos os perfis: os dados não têm data de cancelamento.")
    paginas_ltv = [
        visual("cenarios", "clusteredColumnChart", (20, 100, 1880, 560), {
            "Category": ["Cenarios.perfil"], "Series": ["Cenarios.cenario"], "Y": ["LTV por cenário"]},
            "LTV simulado por perfil e cenário", rotulos),
        visual("valores", "pivotTable", (20, 680, 1880, 300), {
            "Rows": ["Cenarios.cenario"], "Columns": ["Cenarios.perfil"], "Values": ["LTV por cenário"]},
            "Valores", tabela),
    ]
    texto = {"name": "premissa", "layouts": [{"id": 0, "position": {"x": 20, "y": 995, "z": 0, "width": 1880,
                                                                     "height": 60}}],
             "singleVisual": {"visualType": "textbox", "drillFilterOtherVisuals": True, "objects": {"general": [
                 {"properties": {"paragraphs": [{"textRuns": [{"value": premissa, "textStyle": {
                     "fontSize": "14pt", "color": TEXTO}}]}]}}]}}}
    paginas_ltv.append({**texto["layouts"][0]["position"], "config": json.dumps(texto, ensure_ascii=False),
                        "filters": "[]"})
    return [("comparativo", "Perfis lado a lado", lado_a_lado), ("fluxo", "Fluxo de tickets", fluxo),
            ("ltv", "LTV simulado", paginas_ltv)]


def fundo_com_titulo(base: Image.Image, titulo: str) -> Image.Image:
    """O cabeçalho do desenho antigo, com outro título e sem caixas."""
    img = base.copy()
    d = ImageDraw.Draw(img)
    d.rectangle([0, 72, img.width, img.height], fill=base.getpixel((400, 400)))
    d.rectangle([0, 0, 900, 71], fill=img.getpixel((950, 30)))
    d.text((52, 14), titulo, font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34), fill="white")
    return img


def configurar_fundo(config: str, recurso: str) -> str:
    pagina = json.loads(config)
    imagem = pagina["objects"]["background"][0]["properties"]["image"]["image"]
    imagem["name"] = literal(recurso)
    imagem["url"]["expr"]["ResourcePackageItem"]["ItemName"] = recurso
    return json.dumps(pagina, ensure_ascii=False)


def gravar(caminho: Path, objeto) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(objeto, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    shutil.rmtree(SAIDA, ignore_errors=True)
    CSV.mkdir(parents=True)
    with duckdb.connect(str(BANCO), read_only=True) as con:
        base = indicadores.carregar(con)
    dfs = tabelas(indicadores.por_perfil(base), base.tickets)
    for nome, df in dfs.items():
        df.to_csv(CSV / f"{nome}.csv", index=False)

    with zipfile.ZipFile(ORIGEM) as z:
        layout = json.loads(z.read("Report/Layout").decode("utf-16-le"))
        imagem = next(n for n in z.namelist() if n.endswith(".png"))
        tema = next(n for n in z.namelist() if n.endswith("CY24SU10.json"))
        recursos = RELATORIO / "StaticResources"
        (recursos / "RegisteredResources").mkdir(parents=True)
        original = z.read(imagem)
        fundo(original).save(recursos / "RegisteredResources" / Path(imagem).name)
        antiga = Image.open(BytesIO(original)).convert("RGB")
        destino = recursos / "SharedResources" / "BaseThemes" / "CY24SU10.json"
        destino.parent.mkdir(parents=True)
        destino.write_bytes(z.read(tema))

    pagina = layout["sections"][0]
    comum = {k: pagina[k] for k in ("displayOption", "width", "height")}
    secoes = [{**comum, "name": pagina["name"], "config": pagina["config"], "ordinal": 0,
               "displayName": "Jornada do Cliente", "filters": "[]", "visualContainers": visuais(layout)}]
    pacotes = layout["resourcePackages"]
    itens = next(p["resourcePackage"] for p in pacotes if p["resourcePackage"]["name"] == "RegisteredResources")
    for ordem, (nome, titulo, lista) in enumerate(paginas_novas(), start=1):
        recurso = f"{nome}.png"
        fundo_com_titulo(antiga, titulo).save(recursos / "RegisteredResources" / recurso)
        itens["items"].append({"type": 100, "path": recurso, "name": recurso})
        secoes.append({**comum, "name": nome, "displayName": titulo, "ordinal": ordem, "filters": "[]",
                       "config": configurar_fundo(pagina["config"], recurso), "visualContainers": lista})
    gravar(RELATORIO / "report.json", {"config": layout["config"], "layoutOptimization": 0,
                                       "resourcePackages": pacotes, "sections": secoes})
    gravar(RELATORIO / "definition.pbir", {"version": "1.0", "datasetReference": {
        "byPath": {"path": "../JuntaAI.SemanticModel"}, "byConnection": None}})
    gravar(MODELO / "definition.pbism", {"version": "1.0", "settings": {}})
    gravar(MODELO / "model.bim", modelo(dfs))
    gravar(SAIDA / "JuntaAI.pbip", {"version": "1.0", "artifacts": [{"report": {"path": "JuntaAI.Report"}}],
                                    "settings": {"enableAutoRecovery": True}})
    print(SAIDA / "JuntaAI.pbip")


if __name__ == "__main__":
    main()
