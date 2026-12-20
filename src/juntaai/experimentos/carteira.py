"""Segmentação por carteira e valor, sem tickets nem telemetria.

Duas variantes: A, todo o universo, só com variáveis de contrato; B, os clientes com MRR, com as mesmas
variáveis mais o MRR. Satisfação, linha perdida, propostas, contratações, segmento e faixa apenas descrevem
os grupos. Linha perdida tem vínculo mecânico com a carteira vigente: a linha cancelada deixa de contar nela.

Um único comando refaz a análise, do zero e com sementes fixas:
    python -m juntaai.experimentos.carteira        (com ``PYTHONPATH=src``)

Saídas em ``data/experimentos/carteira/``.
"""

import json
import shutil

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from juntaai.analise.clientes import CORTE, montar_clientes
from juntaai.experimentos import criterios as cr
from juntaai.experimentos import comum
from juntaai.experimentos.representacao import transformar
from juntaai.transformacao.silver import BANCO

SAIDA = comum.SAIDA / "carteira"
ROTULOS = SAIDA / "rotulos"

# principais linhas de receita, usadas nos indicadores de posse
LINHAS = {
    "linha_serie_t_licenca": "CDU TOTVS SERIE T",
    "linha_serie_t_saas": "SAAS SERIE T",
    "linha_intera_saas": "SAAS INTERA SOFTWARE",
    "linha_cloud": "CLOUD COMPUTING.",
    "linha_complementar": "SOFTWARE COMPLEMENTAR",
}
MODALIDADES = {
    "mod_tradicional": "modalidade = 'MODALIDADE TRADICIONAL'",
    "mod_assinatura_complementar": "modalidade = 'MODALIDADE ASSINATURA COMPLEMENTAR'",
    "mod_intera": "modalidade LIKE '%INTERA%'",
    "mod_corporativo": "modalidade = 'MODALIDADE CORPORATIVO'",
    "pct_servicos": "modalidade LIKE '%SERVI%'",
}
MARCAS = {
    "marca_varejo": "marca = 'DISTRIBUICAO & VAREJO - CORE'",
    "marca_rh": "marca = 'RH - CORE'",
    "marca_backoffice": "marca = 'BACKOFFICE - CORE'",
    "marca_tecnologia": "marca = 'TECNOLOGIA'",
    "marca_hospitalidade": "marca = 'HOSPITALIDADE - CORE'",
    "marca_supermercados": "marca = 'SUPERMERCADOS - CORE'",
}
FAMILIAS = {
    "pct_saas": "linha_receita LIKE 'SAAS%'",
    "pct_licenca_manutencao": "linha_receita LIKE 'CDU%' OR linha_receita LIKE 'SMS%'",
    "pct_cloud": "linha_receita LIKE 'CLOUD%'",
    "pct_complementar": "linha_receita = 'SOFTWARE COMPLEMENTAR'",
}
COMPOSICAO = ["pct_saas", "pct_licenca_manutencao", "pct_cloud", "pct_servicos", "pct_complementar"]

CONJUNTOS = {
    # amplitude e relacionamento, mais a composição principal
    "P2": ["linhas_vigentes", "produtos_vigentes", "marcas_vigentes", "tempo_casa_anos", "contratos_assinados_12m",
           "meses_desde_ultima_assinatura", "pct_saas", "pct_licenca_manutencao", "pct_servicos"],
    # composição da oferta
    "P3": ["linhas_vigentes", "tempo_casa_anos"] + COMPOSICAO,
}
SEGMENTOS_REGRA = ["porte alto", "linha única", "demais"]
CHAVES = ["variante", "conjunto", "escala", "corte", "pca", "algoritmo", "covariancia", "k"]
AMOSTRAS_NULO = 20


def carregar() -> pd.DataFrame:
    """Universo, com a posse das principais linhas de receita e a linha perdida desde 2020."""
    possui = ", ".join(f"max((linha_receita = '{nome}')::INT) AS {coluna}" for coluna, nome in LINHAS.items())
    with duckdb.connect(str(BANCO), read_only=True) as con:
        df = montar_clientes(con)
        produtos = con.execute(f"SELECT cliente_id, {possui} FROM silver.contratos WHERE vigente GROUP BY 1").df()
        perdidas = con.execute("""
            SELECT cliente_id FROM (
                SELECT cliente_id, linha_receita FROM silver.contratos GROUP BY 1, 2
                HAVING NOT bool_or(vigente)
                   AND bool_or(situacao = 'CANCELADO' AND data_assinatura >= DATE '2020-01-01'))
            GROUP BY 1""").df().cliente_id
    df = df.join(produtos.set_index("cliente_id").reindex(df.index).fillna(0).astype(float))
    df["linha_perdida_2020"] = df.index.isin(perdidas)
    return df


def agrupar(x: np.ndarray, c: dict, semente: int) -> np.ndarray:
    if c["algoritmo"] == "kmeans":
        return KMeans(c["k"], n_init=4, random_state=semente).fit_predict(x)
    return GaussianMixture(c["k"], covariance_type=c["covariancia"], reg_covar=1e-2, n_init=2,
                           random_state=semente).fit(x).predict(x)


def carregar_publicos() -> dict:
    """Variante A (universo) e B (com MRR), com composição de carteira e propostas."""
    df = carregar()
    expressoes = {**MODALIDADES, **MARCAS, **FAMILIAS}
    colunas = ", ".join(f"avg(coalesce({e}, false)::INT) AS {n}" for n, e in expressoes.items())
    with duckdb.connect(str(BANCO), read_only=True) as con:
        p = con.execute(f"SELECT cliente_id, {colunas} FROM silver.contratos WHERE vigente GROUP BY 1").df()
    p = p.set_index("cliente_id").reindex(df.index)
    df = df.drop(columns=[c for c in p if c in df]).join(p)
    df["contratos_por_ano"] = df.contratos_vigentes / df.tempo_casa_anos.clip(lower=1)
    return {"A": df, "B": df[df.mrr.notna()]}


def variaveis(c: dict) -> list[str]:
    return CONJUNTOS[c["conjunto"]] + (["mrr"] if c["variante"] == "B" else [])


class Referencias:
    def __init__(self, df: pd.DataFrame, variante: str):
        porte = df.mrr if variante == "B" else df.contratos_vigentes.astype(float)
        self.contratos = np.log1p(df.contratos_vigentes.to_numpy(float))
        self.mrr = np.log1p(df.mrr.to_numpy(float))
        self.estrato = pd.qcut(porte.rank(method="first"), 3, labels=False).to_numpy()
        self.composicao = df[COMPOSICAO].to_numpy(float)
        self.regras = np.select([porte >= porte.quantile(0.75), df.linhas_vigentes == 1], [0, 1], 2)


def matriz(originais: pd.DataFrame, c: dict) -> np.ndarray:
    if originais.isna().any().any():
        raise ValueError(f"valores ausentes em {c['conjunto']}")
    x = np.column_stack([transformar(originais[v], c["escala"], c["corte"]) for v in originais])
    return PCA(n_components=c["pca"], random_state=0).fit_transform(x) if c["pca"] else x


def estruturais(ref: Referencias, originais: pd.DataFrame, rotulos: np.ndarray) -> dict:
    n = len(rotulos)
    grupos, contagem = np.unique(rotulos, return_counts=True)
    minimo = cr.LIMITES["grupo_min"] * n

    def diferem(partes):
        return any(cr.maior_d(ref.composicao, a, b) >= cr.LIMITES["d_minimo"]
                   for i, a in enumerate(partes) for b in partes[i + 1:])

    ganho = any(diferem([p for p in [(ref.regras == s) & (rotulos == g) for g in grupos] if p.sum() >= minimo])
                for s in range(len(SEGMENTOS_REGRA)))
    estratos = sum(diferem([(ref.estrato == e) & (rotulos == g) for g in grupos]) for e in range(3))
    com_mrr = ~np.isnan(ref.mrr)
    m = {"grupos": len(grupos), "menor_grupo": float(contagem.min() / n), "maior_grupo": float(contagem.max() / n),
         "eta2_contratos": cr.eta2(ref.contratos, rotulos), "eta2_mrr": cr.eta2(ref.mrr[com_mrr], rotulos[com_mrr]),
         "estratos": int(estratos), "arvore": cr.acuracia_arvore(originais, rotulos)}
    m["passa_grupos"] = 5 <= m["grupos"] <= 7
    m["passa_equilibrio"] = (m["menor_grupo"] >= cr.LIMITES["grupo_min"]
                             and m["maior_grupo"] <= cr.LIMITES["grupo_max"])
    m["passa_porte"] = max(m["eta2_contratos"], m["eta2_mrr"]) <= cr.LIMITES["eta2_max"]
    m["passa_alem_porte"] = m["estratos"] >= 2
    m["passa_interpretacao"] = m["arvore"] >= cr.LIMITES["acuracia_arvore"]
    m["passa_ganho"] = bool(ganho)
    return m


def estabilidade(x, c, completa, repeticoes):
    valores, jaccards = [], []
    for r in range(repeticoes):
        linhas = comum.subamostra(len(x), r)
        rotulos = agrupar(x[linhas], c, r)
        valores.append(cr.ari(completa[linhas], rotulos))
        jaccards.append(cr.jaccard_por_grupo(completa[linhas], rotulos))
    return {"ari": float(np.mean(valores)), "jaccard_min": float(pd.DataFrame(jaccards).mean().min())}


def identificar(c: dict) -> str:
    return "-".join(str(c[k]) for k in CHAVES)


def como_config(linha) -> dict:
    c = {k: linha[k] for k in CHAVES}
    c.update(corte=bool(c["corte"]), k=int(c["k"]), pca=float(c["pca"]))
    return c


def configuracoes() -> list[dict]:
    """Grade reduzida: uma preparação (escala robusta, corte no p99, sem redução de dimensionalidade)."""
    return [dict(variante=v, conjunto=w, escala="robusta", corte=True, pca=0.0, algoritmo=a, covariancia=cov, k=k)
            for v in "AB" for w in CONJUNTOS for a, cov in (("kmeans", "-"), ("gmm", "full")) for k in (5, 6, 7)]


def sem_grupos(originais: pd.DataFrame, semente: int) -> pd.DataFrame:
    """Cópula gaussiana: mesmas marginais e correlações de postos, sem estrutura de grupos."""
    n = len(originais)
    z = norm.ppf((originais.rank() - 0.5) / n)
    correlacao = np.corrcoef(z, rowvar=False)
    sorteio = np.random.default_rng(semente).multivariate_normal(np.zeros(z.shape[1]), correlacao, n,
                                                                  method="eigh")
    u = norm.cdf(sorteio)
    return pd.DataFrame({v: np.quantile(originais[v], u[:, j], method="inverted_cdf")
                         for j, v in enumerate(originais)}, index=originais.index)


def silhouette_sem_grupos(originais, c, semente) -> float:
    x = matriz(sem_grupos(originais, semente), c)
    return float(cr.internas(x, agrupar(x, c, 0))["silhouette"])


def validar(df, ref, c) -> dict:
    linha = dict(c, id=identificar(c), n_variaveis=len(variaveis(c)))
    originais = df[variaveis(c)].astype(float)
    x = matriz(originais, c)
    completa = agrupar(x, c, 0)
    np.save(ROTULOS / f"{linha['id']}.npy", completa.astype(np.int8))
    linha.update(estruturais(ref, originais, completa))
    linha.update(cr.internas(x, completa))
    linha.update(estabilidade(x, c, completa, comum.AMOSTRAS))
    linha["ari_sementes"] = float(np.mean([cr.ari(completa, agrupar(x, c, s)) for s in range(1, comum.SEMENTES + 1)]))
    nulos = [silhouette_sem_grupos(originais, c, s) for s in range(AMOSTRAS_NULO)]
    linha["silhouette_nulo_max"] = float(np.max(nulos))
    linha["silhouette_nulo_media"] = float(np.mean(nulos))
    linha["passa_ari"] = linha["ari"] >= cr.LIMITES["ari_amostras"]
    linha["passa_sementes"] = linha["ari_sementes"] >= cr.LIMITES["ari_sementes"]
    linha["passa_jaccard"] = linha["jaccard_min"] >= cr.LIMITES["jaccard_minimo"]
    linha["passa_sem_grupos"] = linha["silhouette"] > linha["silhouette_nulo_max"]
    criterios = [k for k in linha if k.startswith("passa_")]
    linha["criterios_ok"] = int(sum(bool(linha[k]) for k in criterios))
    linha["aprovado"] = all(bool(linha[k]) for k in criterios)
    return linha


def pela_regra(aprovados: pd.DataFrame) -> pd.Series:
    perto = aprovados[aprovados.ari > aprovados.ari.max() - 0.05]
    perto = perto.assign(simplicidade=perto.algoritmo.map({"kmeans": 1, "gmm": 3}))
    return perto.sort_values(["simplicidade", "n_variaveis", "grupos", "ari", "id"],
                             ascending=[True, True, True, False, True]).iloc[0]


def indicadores(df: pd.DataFrame) -> pd.DataFrame:
    """Posse de produto e zeros: a informação binária por trás das variáveis de carteira."""
    b = {f"tem_{n}": df[n] > 0 for n in [*LINHAS, *COMPOSICAO, *MARCAS, *MODALIDADES] if n in df}
    b["linha_unica"] = df.linhas_vigentes == 1
    b["assinou_12m"] = df.contratos_assinados_12m > 0
    return pd.DataFrame(b).loc[:, lambda t: ~t.T.duplicated()].astype(int)


def acuracia_por_indicadores(df, rotulos) -> dict:
    b = indicadores(df)
    cheia = DecisionTreeClassifier(class_weight="balanced", random_state=0)
    completa = cross_val_score(cheia, b, rotulos, cv=5, scoring="balanced_accuracy").mean()
    rasa = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(b, rotulos)
    usados = b.columns[np.argsort(-rasa.feature_importances_)][:3]
    tres = cross_val_score(cheia, b[usados], rotulos, cv=5, scoring="balanced_accuracy").mean()
    return {"acuracia_indicadores": float(completa), "acuracia_3_indicadores": float(tres),
            "tres_indicadores": ", ".join(usados)}


def filtros(originais: pd.DataFrame, rotulos: np.ndarray) -> list[dict]:
    """Para cada grupo, o filtro de até duas condições encadeadas que melhor o recupera."""
    saida = []
    for g in np.unique(rotulos):
        alvo = rotulos == g
        arvore = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0).fit(originais, alvo)
        folhas = arvore.apply(originais)
        t = arvore.tree_
        caminhos = {}

        def descer(no, condicoes):
            if t.children_left[no] < 0:
                caminhos[no] = " e ".join(condicoes)
                return
            v, corte = originais.columns[t.feature[no]], t.threshold[no]
            descer(t.children_left[no], condicoes + [f"{v} <= {corte:.2f}"])
            descer(t.children_right[no], condicoes + [f"{v} > {corte:.2f}"])

        descer(0, [])

        def f1(folha):
            dentro = folhas == folha
            return 2 * (dentro & alvo).sum() / (dentro.sum() + alvo.sum())

        melhor = max(caminhos, key=f1)
        dentro = folhas == melhor
        saida.append({"grupo": f"G{int(g) + 1}", "filtro": caminhos[melhor],
                      "precisao": float(alvo[dentro].mean()), "cobertura": float(dentro[alvo].mean())})
    return saida


def main() -> None:
    shutil.rmtree(SAIDA, ignore_errors=True)
    ROTULOS.mkdir(parents=True)
    publicos = carregar_publicos()
    refs = {v: Referencias(df, v) for v, df in publicos.items()}
    comum.avisar(f"carteira: variante A com {len(publicos['A'])} clientes, B com {len(publicos['B'])}")

    configs = configuracoes()
    with Parallel(n_jobs=comum.PROCESSOS) as paralelo:
        avaliacoes = []
        for i in range(0, len(configs), 6):
            avaliacoes += paralelo(delayed(validar)(publicos[c["variante"]], refs[c["variante"]], c)
                                   for c in configs[i:i + 6])
            pd.DataFrame(avaliacoes).to_csv(SAIDA / "avaliacoes.csv", index=False)
            comum.avisar(f"carteira, avaliação: {len(avaliacoes)}/{len(configs)}")

    v = pd.DataFrame(avaliacoes)
    aprovados = v[v.aprovado.astype(bool)] if len(v) else v
    comum.avisar(f"carteira: {len(aprovados)} de {len(v)} atendem todos os critérios")
    if len(aprovados):
        finalistas = [pela_regra(g) for _, g in aprovados.groupby(["variante", "algoritmo", "grupos"])]
    elif len(v):  # nada aprovado: a mais próxima de cada variante, apenas para descrição
        finalistas = [g.sort_values(["criterios_ok", "silhouette"], ascending=False).iloc[0]
                      for _, g in v.groupby("variante")]
    else:
        return
    f = pd.DataFrame(finalistas)
    f["escolhido"] = False
    if len(aprovados):
        f["escolhido_variante"] = f.id.isin([pela_regra(g).id for _, g in aprovados.groupby("variante")])
        f["escolhido"] = f.id == pela_regra(aprovados).id
    extras, todos_filtros = [], []
    for _, l in f.iterrows():
        df = publicos[l.variante]
        rotulos = np.load(ROTULOS / f"{l.id}.npy")
        extras.append(acuracia_por_indicadores(df, rotulos))
        todos_filtros += [dict(id=l.id, **x)
                          for x in filtros(df[variaveis(como_config(l))].astype(float), rotulos)]
    f = pd.concat([f.reset_index(drop=True), pd.DataFrame(extras)], axis=1)
    f.to_csv(SAIDA / "finalistas.csv", index=False)
    pd.DataFrame(todos_filtros).to_csv(SAIDA / "filtros.csv", index=False)
    (SAIDA / "resumo.json").write_text(json.dumps({"corte": str(CORTE), "aprovados": int(len(aprovados)),
                                                   "avaliados": int(len(v))}), encoding="utf-8")
    comum.avisar(f"carteira: {len(f)} finalistas descritos")


if __name__ == "__main__":
    main()
