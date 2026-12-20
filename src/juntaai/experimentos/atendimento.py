"""Segmentação dos clientes com MRR e ticket nos últimos 12 meses, por carteira, valor e suporte.

Os demais clientes do universo são segmentados por regra (sem ticket; sem MRR). A satisfação não forma os
grupos: serve para descrevê-los, assim como a linha de receita perdida. Só K-Means e mistura gaussiana.

Um único comando refaz a análise inteira, do zero e com sementes fixas, a partir da camada silver:
    python -m juntaai.experimentos.atendimento        (com ``PYTHONPATH=src``)

Saídas em ``data/experimentos/atendimento/``: tentativas, avaliações completas, finalistas, referência sem
grupos e rótulos.
"""

import json
import shutil

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from juntaai.experimentos import criterios as cr
from juntaai.experimentos import executar as ex
from juntaai.experimentos.produtos import FAMILIAS, LINHAS, variaveis_de_produto
from juntaai.experimentos.representacao import base, residualizar, transformar
from juntaai.transformacao.silver import BANCO

SAIDA = ex.SAIDA / "atendimento"
ROTULOS = SAIDA / "rotulos"

W1 = ["mrr", "linhas_vigentes", "tickets_por_contrato", "pct_tickets_admin"]
W2 = W1 + ["tempo_casa_anos", "assinou_12m", "variacao_tickets_6m", "pct_alta_prioridade"]
CONJUNTOS = {
    "W1": W1,
    "W2": W2,
    "W3": W2 + ["pct_problema_incidente", "meses_com_ticket_12m", "dias_ate_atualizacao", "tickets_recencia_dias"],
    "W4": W2 + FAMILIAS + list(LINHAS),
    "W5": ["mrr", "tickets_por_contrato", "pct_tickets_admin", "pct_alta_prioridade", "pct_problema_incidente",
           "variacao_tickets_6m"],
    "W6": W2,  # comportamento residualizado em contratos e MRR
}
RESIDUALIZADAS = ["tickets_por_contrato", "pct_tickets_admin", "variacao_tickets_6m", "pct_alta_prioridade"]
SEGMENTOS_REGRA = ["com atrito", "alto valor", "demais"]
CHAVES = ["conjunto", "escala", "corte", "pca", "algoritmo", "covariancia", "k"]
LIMITES = {"k_min": 5, "k_max": 7, "estratos_minimo": 2}


def carregar() -> pd.DataFrame:
    """Universo inteiro, com as variáveis derivadas, a composição de produtos e a linha perdida desde 2020."""
    df = ex.carregar()
    df = base(df.join(variaveis_de_produto(df)))
    with duckdb.connect(str(BANCO), read_only=True) as con:
        perdidas = con.execute("""
            SELECT cliente_id FROM (
                SELECT cliente_id, linha_receita FROM silver.contratos GROUP BY 1, 2
                HAVING NOT bool_or(vigente)
                   AND bool_or(situacao = 'CANCELADO' AND data_assinatura >= DATE '2020-01-01'))
            GROUP BY 1""").df().cliente_id
    df["linha_perdida_2020"] = df.index.isin(perdidas)
    return df


def segmento_fora(df: pd.DataFrame) -> pd.Series:
    """Segmento por regra de quem não entra no agrupamento; nulo para o público."""
    return pd.Series(np.select([df.tickets_12m == 0, df.mrr.isna()], ["sem ticket", "sem MRR"], None),
                     index=df.index)


def publico(df: pd.DataFrame) -> pd.DataFrame:
    return df[segmento_fora(df).isna()]


class Referencias:
    """Porte, estratos, variáveis de comportamento e regras do público."""

    def __init__(self, df: pd.DataFrame):
        self.contratos = np.log1p(df.contratos_vigentes.to_numpy(float))
        self.mrr = np.log1p(df.mrr.to_numpy(float))
        self.estrato = pd.qcut(df.mrr, 3, labels=False).to_numpy()
        valores = df[cr.ALEM_DO_PORTE].astype(float)
        valores["tickets_por_contrato"] = np.log1p(valores.tickets_por_contrato)
        valores.loc[df.sem_sup, "sat_suporte"] = np.nan
        valores.loc[df.sem_rel, "sat_relacional"] = np.nan
        self.comportamento = valores.to_numpy()
        atrito = ((df.sup_pct_detrator >= 0.5) & (df.sup_respostas >= 2)) | \
                 ((df.rel_nota_ultima <= 6) & (df.rel_recencia_dias <= 365))
        self.regras = np.select([atrito, df.mrr >= df.mrr.quantile(0.75)], [0, 1], 2)


def representar(df: pd.DataFrame, c: dict):
    """Matriz do modelo e variáveis em unidade original. Nenhuma variável tem valor ausente no público."""
    variaveis = CONJUNTOS[c["conjunto"]]
    originais = df[variaveis].astype(float)
    if originais.isna().any().any():
        raise ValueError(f"valores ausentes em {c['conjunto']}")
    dados = residualizar(df, RESIDUALIZADAS) if c["conjunto"] == "W6" else df
    x = np.column_stack([transformar(dados[v], c["escala"], c["corte"]) for v in variaveis])
    if c["pca"]:
        x = PCA(n_components=c["pca"], random_state=0).fit_transform(x)
    return x, originais


def agrupar(x: np.ndarray, c: dict, semente: int) -> np.ndarray:
    if c["algoritmo"] == "kmeans":
        return KMeans(c["k"], n_init=4, random_state=semente).fit_predict(x)
    return GaussianMixture(c["k"], covariance_type=c["covariancia"], reg_covar=1e-2, n_init=2,
                           random_state=semente).fit(x).predict(x)


def identificar(c: dict) -> str:
    return "-".join(str(c[k]) for k in CHAVES)


def configuracoes() -> list[dict]:
    algoritmos = [("kmeans", "-")] + [("gmm", cov) for cov in ("full", "tied", "diag", "spherical")]
    return [dict(conjunto=w, escala=escala, corte=corte, pca=pca, algoritmo=a, covariancia=cov, k=k)
            for w in CONJUNTOS for escala in ("robusta", "quantil") for corte in (False, True)
            for pca in (0.0, 0.7, 0.9) for a, cov in algoritmos for k in range(4, 9)]


def estruturais(ref: Referencias, originais: pd.DataFrame, rotulos: np.ndarray) -> dict:
    n = len(rotulos)
    grupos, contagem = np.unique(rotulos, return_counts=True)
    minimo = cr.LIMITES["grupo_min"] * n
    ganho = False
    for segmento in range(len(SEGMENTOS_REGRA)):
        partes = [(ref.regras == segmento) & (rotulos == g) for g in grupos]
        partes = [p for p in partes if p.sum() >= minimo]
        ganho |= any(cr.maior_d(ref.comportamento, a, b) >= cr.LIMITES["d_minimo"]
                     for i, a in enumerate(partes) for b in partes[i + 1:])
    estratos = sum(any(cr.maior_d(ref.comportamento, (ref.estrato == e) & (rotulos == g),
                                  (ref.estrato == e) & (rotulos == h)) >= cr.LIMITES["d_minimo"]
                       for i, g in enumerate(grupos) for h in grupos[i + 1:]) for e in range(3))
    m = {"grupos": len(grupos), "menor_grupo": float(contagem.min() / n), "maior_grupo": float(contagem.max() / n),
         "eta2_contratos": cr.eta2(ref.contratos, rotulos), "eta2_mrr": cr.eta2(ref.mrr, rotulos),
         "estratos": int(estratos), "arvore": cr.acuracia_arvore(originais, rotulos), "ganho_regras": bool(ganho)}
    m["passa_grupos"] = LIMITES["k_min"] <= m["grupos"] <= LIMITES["k_max"]
    m["passa_equilibrio"] = (m["menor_grupo"] >= cr.LIMITES["grupo_min"]
                             and m["maior_grupo"] <= cr.LIMITES["grupo_max"])
    m["passa_porte"] = max(m["eta2_contratos"], m["eta2_mrr"]) <= cr.LIMITES["eta2_max"]
    m["passa_alem_porte"] = m["estratos"] >= LIMITES["estratos_minimo"]
    m["passa_interpretacao"] = m["arvore"] >= cr.LIMITES["acuracia_arvore"]
    m["passa_ganho"] = m["ganho_regras"]
    return m


def estabilidade(x, c, completa, repeticoes):
    valores, jaccards = [], []
    for r in range(repeticoes):
        linhas = ex.subamostra(len(x), r)
        rotulos = agrupar(x[linhas], c, r)
        valores.append(cr.ari(completa[linhas], rotulos))
        jaccards.append(cr.jaccard_por_grupo(completa[linhas], rotulos))
    por_grupo = pd.DataFrame(jaccards).mean()
    return {"ari": float(np.mean(valores)), "jaccard_min": float(por_grupo.min()),
            "jaccard": json.dumps({int(k): round(float(v), 3) for k, v in por_grupo.items()})}


def triar(df, ref, c) -> dict:
    linha = dict(c, id=identificar(c), n_variaveis=len(CONJUNTOS[c["conjunto"]]))
    try:
        x, originais = representar(df, c)
        completa = agrupar(x, c, 0)
        linha.update(estruturais(ref, originais, completa))
        linha.update(cr.internas(x, completa))
        linha.update(estabilidade(x, c, completa, 5))
    except Exception as erro:  # a tentativa fica registrada com o motivo da falha
        linha["erro"] = f"{type(erro).__name__}: {erro}"[:200]
    return linha


def validar(df, ref, c) -> dict:
    linha = dict(c, id=identificar(c), n_variaveis=len(CONJUNTOS[c["conjunto"]]))
    x, originais = representar(df, c)
    completa = agrupar(x, c, 0)
    np.save(ROTULOS / f"{linha['id']}.npy", completa.astype(np.int8))
    linha.update(estruturais(ref, originais, completa))
    linha.update(cr.internas(x, completa))
    linha.update(estabilidade(x, c, completa, ex.AMOSTRAS))
    linha["ari_sementes"] = float(np.mean([cr.ari(completa, agrupar(x, c, s)) for s in range(1, ex.SEMENTES + 1)]))
    linha["passa_ari"] = linha["ari"] >= cr.LIMITES["ari_amostras"]
    linha["passa_sementes"] = linha["ari_sementes"] >= cr.LIMITES["ari_sementes"]
    linha["passa_jaccard"] = linha["jaccard_min"] >= cr.LIMITES["jaccard_minimo"]
    criterios = [k for k in linha if k.startswith("passa_")]
    linha["criterios_ok"] = int(sum(bool(linha[k]) for k in criterios))
    linha["aprovado"] = all(bool(linha[k]) for k in criterios)
    return linha


def como_config(linha) -> dict:
    c = {k: linha[k] for k in CHAVES}
    c.update(corte=bool(c["corte"]), k=int(c["k"]), pca=float(c["pca"]))
    return c


def pela_regra(aprovados: pd.DataFrame) -> pd.Series:
    """Entre os equivalentes em ARI, o mais simples: K-Means, menos variáveis, menos grupos."""
    perto = aprovados[aprovados.ari > aprovados.ari.max() - 0.05]
    perto = perto.assign(simplicidade=perto.algoritmo.map({"kmeans": 1, "gmm": 3}))
    return perto.sort_values(["simplicidade", "n_variaveis", "grupos", "ari", "id"],
                             ascending=[True, True, True, False, True]).iloc[0]


def nulo(df, c, semente) -> dict:
    """Mesma configuração em dados sem grupos, com as marginais e correlações do público."""
    dados = ex.sintetico(df, semente)
    # o sorteio não preserva a relação entre as colunas de tickets; nenhuma fica ausente
    x, _ = representar(dados, c)
    completa = agrupar(x, c, 0)
    return {"id": identificar(c), "semente": semente, "ari": estabilidade(x, c, completa, 10)["ari"],
            "silhouette": cr.internas(x, completa)["silhouette"]}


def indicadores_de_zero(df: pd.DataFrame) -> pd.DataFrame:
    """Só a presença ou ausência de cada tipo de ticket."""
    return pd.DataFrame({"sem_alta_prioridade": df.pct_alta_prioridade == 0,
                         "sem_problema": df.pct_problema_incidente == 0,
                         "sem_administrativo": df.pct_tickets_admin == 0,
                         "so_administrativo": df.pct_tickets_admin == 1}, index=df.index).astype(int)


def acuracia_por_zeros(df: pd.DataFrame, rotulos: np.ndarray) -> float:
    """Acurácia balanceada (5 partes) de uma árvore que prevê o grupo apenas pelos indicadores de zero."""
    arvore = DecisionTreeClassifier(class_weight="balanced", random_state=0)
    return float(cross_val_score(arvore, indicadores_de_zero(df), rotulos, cv=5,
                                 scoring="balanced_accuracy").mean())


def main() -> None:
    shutil.rmtree(SAIDA, ignore_errors=True)
    ROTULOS.mkdir(parents=True)
    tudo = carregar()
    df = publico(tudo)
    ref = Referencias(df)
    fora = segmento_fora(tudo).value_counts()
    ex.avisar(f"atendimento: público de {len(df)} clientes ({100 * df.mrr.sum() / tudo.mrr.sum():.0f}% do MRR); "
              f"sem ticket {fora.get('sem ticket', 0)}, sem MRR {fora.get('sem MRR', 0)}")

    configs = configuracoes()
    with Parallel(n_jobs=ex.PROCESSOS) as paralelo:
        linhas = []
        for i in range(0, len(configs), 300):
            linhas += paralelo(delayed(triar)(df, ref, c) for c in configs[i:i + 300])
            pd.DataFrame(linhas).to_csv(SAIDA / "tentativas.csv", index=False)
            ex.avisar(f"atendimento, triagem: {len(linhas)}/{len(configs)}")
        t = pd.DataFrame(linhas)
        estrut = ["passa_grupos", "passa_equilibrio", "passa_porte", "passa_alem_porte", "passa_interpretacao",
                  "passa_ganho"]
        passam = t[t.ari.notna() & t[estrut].fillna(False).astype(bool).all(axis=1) & (t.ari >= 0.75)]
        candidatos = passam.sort_values(["ari", "id"], ascending=[False, True]) \
            .drop_duplicates(["algoritmo", "conjunto", "grupos"])
        ex.avisar(f"atendimento: {len(passam)} configurações passam nos estruturais com ARI >= 0,75; "
                  f"{len(candidatos)} vão à avaliação completa")
        v = pd.DataFrame(paralelo(delayed(validar)(df, ref, como_config(l)) for _, l in candidatos.iterrows()))
        if v.empty:
            v = pd.DataFrame(columns=["id", "aprovado"])
        v.to_csv(SAIDA / "avaliacoes.csv", index=False)
        aprovados = v[v.aprovado.astype(bool)]
        ex.avisar(f"atendimento: {len(aprovados)} de {len(v)} atendem todos os critérios")
        if aprovados.empty:
            return

        finalistas = [pela_regra(g) for _, g in aprovados.groupby(["algoritmo", "grupos"])]
        escolhido = pela_regra(aprovados)
        finalistas = pd.DataFrame(finalistas)
        finalistas["escolhido"] = finalistas.id == escolhido.id
        finalistas["acuracia_zeros"] = [acuracia_por_zeros(df, np.load(ROTULOS / f"{i}.npy")) for i in finalistas.id]
        finalistas.to_csv(SAIDA / "finalistas.csv", index=False)
        medidas = paralelo(delayed(nulo)(df, como_config(l), s)
                           for _, l in finalistas.iterrows() for s in range(20))
        pd.DataFrame(medidas).to_csv(SAIDA / "nulo.csv", index=False)
    ex.avisar(f"atendimento: escolhido {escolhido.id} ({int(escolhido.grupos)} grupos, ARI {escolhido.ari:.2f}); "
              f"{len(finalistas)} finalistas com referência sem grupos")


if __name__ == "__main__":
    main()
