"""Execução dos experimentos de agrupamento, em etapas retomáveis.

Cada tentativa é uma linha em ``data/experimentos/tentativas.csv``; os rótulos das soluções e das
reamostragens ficam em ``data/experimentos/rotulos/``. Tudo tem semente fixa. Os critérios de aceite estão em
``juntaai.experimentos.criterios.LIMITES``.

Uso, a partir da raiz do projeto:
    python -m juntaai.experimentos.executar [etapa ...]
com etapas entre ``referencias triagem algoritmos hiper validacao consenso nulo importancia``
(todas, na ordem, se nenhuma for informada). Requer ``PYTHONPATH=src``.
"""

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

from juntaai.analise.clientes import montar_clientes
from juntaai.experimentos import criterios as cr
from juntaai.experimentos.modelos import ajustar, kpod
from juntaai.experimentos.representacao import CONJUNTOS, preparar
from juntaai.transformacao.silver import BANCO, RAIZ

SAIDA = RAIZ / "data" / "experimentos"
ROTULOS = SAIDA / "rotulos"
TENTATIVAS = SAIDA / "tentativas.csv"
PROCESSOS = int(os.environ.get("PROCESSOS", 5))
AMOSTRAS, SEMENTES, FRACAO = 100, 20, 0.8
# ordem de simplicidade para escolher entre soluções equivalentes
SIMPLICIDADE = {"kmeans": 1, "ward": 2, "medio": 2, "gmm": 3, "kprototipos": 4, "classes_latentes": 4,
                "gower_pam": 4, "hdbscan": 5, "umap_hdbscan": 5, "consenso": 6}
CHAVES = ["conjunto", "tipo", "escala", "corte", "pca", "m", "desenho", "algoritmo", "k", "params"]


def avisar(texto: str) -> None:
    linha = f"[{datetime.now():%H:%M}] {texto}"
    print(linha, flush=True)
    if os.environ.get("PROGRESSO"):
        with open(os.environ["PROGRESSO"], "a", encoding="utf-8") as f:
            f.write(linha + "\n")


def carregar() -> pd.DataFrame:
    with duckdb.connect(str(BANCO), read_only=True) as con:
        return montar_clientes(con)


def configuracao(algoritmo, k, conjunto="V2", tipo="cat", escala="robusta", corte=False, pca=0.0,
                 m=3, desenho="unico", params="{}") -> dict:
    return dict(conjunto=conjunto, tipo=tipo, escala=escala, corte=bool(corte), pca=float(pca), m=int(m),
                desenho=desenho, algoritmo=algoritmo, k=int(k), params=params)


def como_config(linha) -> dict:
    """Configuração com os tipos originais a partir de uma linha lida do CSV."""
    c = {x: linha[x] for x in CHAVES}
    c.update(corte=bool(c["corte"]), k=int(c["k"]), m=int(c["m"]), pca=float(c["pca"]))
    return c


def identificar(c: dict) -> str:
    return hashlib.md5(json.dumps({x: c[x] for x in CHAVES}, sort_keys=True).encode()).hexdigest()[:10]


class Solucao:
    """Uma configuração aplicada a uma tabela de clientes, com o desenho (único ou dois estágios)."""

    def __init__(self, df, c, sem=(), representacao=None):
        self.c = c
        self.rep = representacao or preparar(df, c["conjunto"], c["tipo"], c["escala"], c["corte"], c["pca"],
                                             c["m"], sem)
        self.fora = cr.sem_interacao(df) if c["desenho"] == "dois" else np.zeros(len(df), bool)
        self.dentro = np.flatnonzero(~self.fora)
        self.cache = {}
        self._rep_dentro = None

    def rotular(self, linhas: np.ndarray, semente: int) -> np.ndarray:
        """Rótulos das linhas pedidas. No desenho de dois estágios o grupo sem interação é o último."""
        c, params = self.c, json.loads(self.c["params"])
        agrupar = linhas[~self.fora[linhas]]
        rotulos = ajustar(c["algoritmo"], self.rep, agrupar, c["k"], semente, params, self.cache)
        saida = np.full(len(linhas), rotulos.max() + 1)
        saida[~self.fora[linhas]] = rotulos
        return saida


def subamostra(n: int, semente: int, fracao: float = FRACAO) -> np.ndarray:
    return np.sort(np.random.RandomState(1000 + semente).choice(n, int(fracao * n), replace=False))


def estabilidade(sol: Solucao, completa: np.ndarray, repeticoes: int):
    n = len(completa)
    valores, internos, jaccards = [], [], []
    matriz = np.full((repeticoes, n), -2, np.int8)
    for r in range(repeticoes):
        linhas = subamostra(n, r)
        rotulos = sol.rotular(linhas, r)
        matriz[r, linhas] = rotulos
        valores.append(cr.ari(completa[linhas], rotulos))
        agrupados = ~sol.fora[linhas]
        internos.append(cr.ari(completa[linhas][agrupados], rotulos[agrupados]))
        jaccards.append(cr.jaccard_por_grupo(completa[linhas], rotulos))
    por_grupo = pd.DataFrame(jaccards).mean()
    return {"ari": float(np.mean(valores)), "ari_desvio": float(np.std(valores)),
            "ari_agrupados": float(np.mean(internos)),
            "jaccard_min": float(por_grupo.min()) if len(por_grupo) else 0.0,
            "jaccard": json.dumps({int(k): round(float(v), 3) for k, v in por_grupo.items()})}, matriz


def triar(df, ref, c, repeticoes=5) -> dict:
    """Solução completa, critérios estruturais e uma estimativa de estabilidade."""
    inicio = time.time()
    linha = dict(c, id=identificar(c))
    try:
        sol = Solucao(df, c)
        completa = sol.rotular(np.arange(len(df)), 0)
        np.save(ROTULOS / f"{linha['id']}.npy", completa.astype(np.int8))
        linha.update(cr.estruturais(ref, sol.rep.originais, completa), n_variaveis=len(sol.rep.variaveis))
        linha.update(cr.internas(sol.rep.x, completa))
        linha.update(estabilidade(sol, completa, repeticoes)[0], repeticoes=repeticoes)
    except Exception as erro:  # a tentativa fica registrada com o motivo da falha
        linha["erro"] = f"{type(erro).__name__}: {erro}"[:200]
    linha["segundos"] = round(time.time() - inicio, 1)
    return linha


def validar(df, ref, c) -> dict:
    """Avaliação completa: 100 subamostras, 20 sementes, bootstrap e prediction strength."""
    linha = dict(c, id=identificar(c))
    sol = Solucao(df, c)
    n = len(df)
    completa = sol.rotular(np.arange(n), 0)
    linha.update(cr.estruturais(ref, sol.rep.originais, completa), n_variaveis=len(sol.rep.variaveis))
    linha.update(cr.internas(sol.rep.x, completa))
    medidas, matriz = estabilidade(sol, completa, AMOSTRAS)
    np.save(ROTULOS / f"{linha['id']}_amostras.npy", matriz)
    linha.update(medidas, repeticoes=AMOSTRAS)
    linha["ari_sementes"] = float(np.mean([cr.ari(completa, sol.rotular(np.arange(n), s))
                                          for s in range(1, SEMENTES + 1)]))
    boot = []
    for r in range(50):
        linhas = np.random.RandomState(5000 + r).randint(0, n, n)
        if c["algoritmo"] == "gower_pam" and r >= 20:
            break
        rotulos = sol.rotular(linhas, r)
        _, primeiro = np.unique(linhas, return_index=True)
        boot.append(cr.jaccard_por_grupo(completa[linhas[primeiro]], rotulos[primeiro]))
    linha["jaccard_bootstrap_min"] = float(pd.DataFrame(boot).mean().min())
    linha["prediction_strength"] = prediction_strength(sol, completa)
    return aprovar(linha)


def prediction_strength(sol: Solucao, completa: np.ndarray, divisoes: int = 5) -> float:
    """Concordância, no pior grupo, entre agrupar a metade de teste e atribuí-la aos centroides do treino."""
    x = sol.rep.x
    agrupados = sol.dentro[completa[sol.dentro] >= 0]
    valores = []
    for d in range(divisoes):
        ordem = np.random.RandomState(9000 + d).permutation(agrupados)
        treino, teste = np.sort(ordem[: len(ordem) // 2]), np.sort(ordem[len(ordem) // 2:])
        r_treino, r_teste = sol.rotular(treino, d), sol.rotular(teste, d)
        centros = np.array([np.nanmean(x[treino][r_treino == g], axis=0) for g in np.unique(r_treino) if g >= 0])
        if not len(centros):
            return 0.0
        dist = np.nansum((x[teste][:, None, :] - centros[None]) ** 2, axis=2)
        previsto = dist.argmin(1)
        forcas = []
        for g in np.unique(r_teste[r_teste >= 0]):
            p = previsto[r_teste == g]
            m = len(p)
            if m > 1:
                c = np.bincount(p)
                forcas.append((c * (c - 1)).sum() / (m * (m - 1)))
        valores.append(min(forcas, default=0.0))
    return float(np.mean(valores))


def aprovar(linha: dict) -> dict:
    linha["passa_ari"] = linha["ari"] >= cr.LIMITES["ari_amostras"]
    linha["passa_sementes"] = linha["ari_sementes"] >= cr.LIMITES["ari_sementes"]
    linha["passa_jaccard"] = linha["jaccard_min"] >= cr.LIMITES["jaccard_minimo"]
    criterios = [k for k in linha if k.startswith("passa_")]
    linha["criterios_ok"] = int(sum(bool(linha[k]) for k in criterios))
    linha["aprovado"] = all(bool(linha[k]) for k in criterios)
    return linha


def ler() -> pd.DataFrame:
    return pd.read_csv(TENTATIVAS) if TENTATIVAS.exists() else pd.DataFrame(columns=["etapa", "id"])


def gravar(etapa: str, linhas: list[dict]) -> pd.DataFrame:
    tudo = pd.concat([ler(), pd.DataFrame(linhas).assign(etapa=etapa)], ignore_index=True)
    tudo = tudo.drop_duplicates(["etapa", "id"], keep="last")
    tudo.to_csv(TENTATIVAS, index=False)
    return tudo


def executar_lote(etapa, funcao, df, ref, configs, bloco=None) -> pd.DataFrame:
    """Roda as configurações em paralelo, gravando a cada bloco; o que já foi gravado não é refeito."""
    feitas = set(ler().query("etapa == @etapa").id)
    pendentes = [c for c in {identificar(c): c for c in configs}.values() if identificar(c) not in feitas]
    bloco = bloco or max(PROCESSOS * 8, len(pendentes) // 8 + 1)
    inicio = time.time()
    with Parallel(n_jobs=PROCESSOS) as paralelo:
        for i in range(0, len(pendentes), bloco):
            linhas = paralelo(delayed(funcao)(df, ref, c) for c in pendentes[i:i + bloco])
            gravar(etapa, linhas)
            feito = min(i + bloco, len(pendentes))
            avisar(f"{etapa}: {feito}/{len(pendentes)} configurações ({(time.time() - inicio) / 60:.0f} min)")
    return ler().query("etapa == @etapa")


# --- etapas ---------------------------------------------------------------------------------------

def etapa_referencias(df, ref):
    linhas = []
    r = ref.regras
    originais = preparar(df).originais
    aris, jaccards = [], []
    for s in range(AMOSTRAS):
        amostra = subamostra(len(df), s)
        refeito = cr.regras(df.iloc[amostra])  # o quartil de MRR é recalculado na amostra
        aris.append(cr.ari(r[amostra], refeito))
        jaccards.append(cr.jaccard_por_grupo(r[amostra], refeito))
    por_grupo = pd.DataFrame(jaccards).mean()
    np.save(ROTULOS / "regras.npy", r.astype(np.int8))
    linhas.append(dict(configuracao("regras", 4), id="regras", n_variaveis=4, **cr.estruturais(ref, originais, r),
                       ari=float(np.mean(aris)), jaccard_min=float(por_grupo.min()),
                       jaccard=json.dumps({int(g): round(float(j), 3) for g, j in por_grupo.items()})))
    porte = np.column_stack([ref.contratos, ref.mrr])
    porte = (porte - np.nanmean(porte, axis=0)) / np.nanstd(porte, axis=0)
    for k in (3, 4, 5):
        rotulos = kpod(porte, k, 0)
        linhas.append(dict(configuracao("kmeans_porte", k), id=f"porte{k}", n_variaveis=2,
                           **cr.estruturais(ref, originais, rotulos)))
    gravar("referencias", linhas)
    avisar("referências (regras e K-Means só com porte): "
           + "; ".join(f"{l['algoritmo']} grupos={l['grupos']} eta2 contratos {l['eta2_contratos']:.2f}" for l in linhas))


def etapa_triagem(df, ref):
    configs = []
    for conjunto in ("V1", "V2", "V3", "V4"):
        for tipo in ("num", "cat"):
            for escala in ("robusta", "quantil"):
                for corte in (False, True):
                    for pca in ((0.0,) if tipo == "num" else (0.0, 0.7, 0.9)):
                        for desenho in ("unico", "dois"):
                            for algoritmo in ("kmeans", "gmm"):
                                configs += [configuracao(algoritmo, k, conjunto, tipo, escala, corte, pca,
                                                         desenho=desenho) for k in range(2, 9)]
    avisar(f"triagem: {len(configs)} configurações")
    executar_lote("triagem", triar, df, ref, configs)


def pontuar(t: pd.DataFrame) -> pd.DataFrame:
    estruturais = ["passa_k", "passa_equilibrio", "passa_porte", "passa_alem_porte", "passa_interpretacao",
                   "passa_ganho"]
    t = t[t.ari.notna()].copy()
    t["estruturais_ok"] = t[estruturais].astype(bool).sum(axis=1)
    return t.sort_values(["estruturais_ok", "ari"], ascending=False)


def melhores_representacoes(t: pd.DataFrame) -> list[dict]:
    """Duas representações categóricas e uma numérica com melhor resultado na triagem."""
    campos = ["conjunto", "tipo", "escala", "corte", "pca", "desenho"]
    ordenadas = pontuar(t)
    escolhidas = []
    for tipo, quantas in (("cat", 2), ("num", 1)):
        do_tipo = ordenadas[ordenadas.tipo == tipo].drop_duplicates(campos)
        # as duas categóricas não repetem o mesmo par de conjunto e desenho
        escolhidas += do_tipo.drop_duplicates(["conjunto", "desenho"]).head(quantas)[campos].to_dict("records")
    return escolhidas


def etapa_algoritmos(df, ref):
    global PROCESSOS
    reps = melhores_representacoes(ler().query("etapa == 'triagem'"))
    avisar("representações levadas à comparação de algoritmos: "
           + "; ".join(f"{r['conjunto']}/{r['tipo']}/{r['desenho']}" for r in reps))
    configs, caros = [], []
    for r in reps:
        r = dict(r, corte=bool(r["corte"]))
        ks = range(2, 9)
        configs += [configuracao("classes_latentes", k, **r) for k in ks]
        caros += [configuracao("gower_pam", k, **dict(r, pca=0.0)) for k in ks]
        if r["tipo"] == "cat":
            configs += [configuracao("ward", k, **r) for k in ks]
            configs += [configuracao("medio", k, **r) for k in ks]
            configs += [configuracao("kprototipos", k, **dict(r, pca=0.0)) for k in ks]
            for cov in ("tied", "diag", "spherical"):
                configs += [configuracao("gmm", k, params=json.dumps({"covariancia": cov}), **r) for k in ks]
            for grupo in (100, 300, 500):
                for amostras in (5, 25, 100):
                    for selecao in ("eom", "leaf"):
                        p = {"min_grupo": grupo, "min_amostras": amostras, "selecao": selecao}
                        configs.append(configuracao("hdbscan", 0, params=json.dumps(p), **r))
            for vizinhos in (15, 30, 100):
                for dim in (2, 5, 10):
                    for grupo in (300, 500):
                        p = {"vizinhos": vizinhos, "dim": dim, "min_grupo": grupo}
                        configs.append(configuracao("umap_hdbscan", 0, params=json.dumps(p), **r))
    executar_lote("algoritmos", triar, df, ref, configs)
    # Gower usa uma matriz n x n por processo: roda com menos paralelismo
    antes, PROCESSOS = PROCESSOS, 2
    executar_lote("algoritmos", triar, df, ref, caros, bloco=7)
    PROCESSOS = antes


def etapa_hiper(df, ref):
    """Sensibilidade das melhores soluções à contração das notas, ao número de inícios e à regularização."""
    t = pontuar(ler().query("etapa in ['triagem', 'algoritmos']"))
    melhores = t[t.grupos.between(3, 8)].drop_duplicates(["algoritmo", "conjunto", "desenho"]).head(12)
    configs = []
    for c in map(como_config, melhores[CHAVES].to_dict("records")):
        params = json.loads(c["params"])
        configs += [dict(c, m=m) for m in (1, 10)]
        if c["algoritmo"] == "kmeans":
            configs.append(dict(c, params=json.dumps(dict(params, n_init=30))))
        if c["algoritmo"] == "gmm" and c["tipo"] == "cat":
            configs += [dict(c, params=json.dumps(dict(params, reg=reg))) for reg in (1e-4, 1e-1)]
    executar_lote("hiper", triar, df, ref, configs)


def candidatos_a_validacao(maximo: int = 36) -> list[dict]:
    """Quem passa nos critérios estruturais e chega perto no ARI, mais o melhor de cada algoritmo."""
    t = pontuar(ler().query("etapa in ['triagem', 'algoritmos', 'hiper']"))
    passam = t[(t.estruturais_ok == 6) & (t.ari >= cr.LIMITES["ari_amostras"] - 0.05)]
    # entre os que passam: até dois por algoritmo, representação e k, e depois os de maior ARI
    diversos = passam.sort_values("ari", ascending=False).groupby(["algoritmo", "conjunto", "desenho"]).head(2)
    simples = passam.assign(s=passam.algoritmo.map(SIMPLICIDADE)).sort_values(["s", "n_variaveis", "grupos"]).head(6)
    por_algoritmo = t[t.grupos.between(3, 7)].drop_duplicates("algoritmo")
    # UMAP custa minutos por ajuste; com grupo dissolvido já na triagem (Jaccard < 0,5) não vai à avaliação completa
    por_algoritmo = por_algoritmo[~((por_algoritmo.algoritmo == "umap_hdbscan") & (por_algoritmo.jaccard_min < 0.5))]
    escolha = pd.concat([diversos.head(maximo - 6), simples, por_algoritmo]).drop_duplicates("id")
    avisar(f"{len(passam)} configurações passam nos 6 critérios estruturais com ARI de triagem >= 0,75; "
           f"{len(escolha)} vão para a avaliação completa")
    return [como_config(c) for c in escolha[CHAVES].to_dict("records")]


def etapa_validacao(df, ref):
    global PROCESSOS
    configs = candidatos_a_validacao()
    leves = [c for c in configs if c["algoritmo"] not in ("gower_pam", "umap_hdbscan")]
    pesados = [c for c in configs if c not in leves]
    executar_lote("validacao", validar, df, ref, leves, bloco=2 * PROCESSOS)
    antes, PROCESSOS = PROCESSOS, 2
    executar_lote("validacao", validar, df, ref, pesados, bloco=2)
    PROCESSOS = antes
    v = ler().query("etapa == 'validacao'")
    avisar(f"validação completa: {int(v.aprovado.astype(bool).sum())} de {len(v)} atendem todos os critérios")


def rotulos_consenso(matrizes: list[np.ndarray], linhas: np.ndarray, k: int, semente: int) -> np.ndarray:
    """K-Means sobre os indicadores dos grupos de cada base, equivalente a agrupar a coassociação."""
    h = np.column_stack([(m[linhas][:, None] == np.unique(m[linhas])[None]).astype(float) for m in matrizes])
    unicos, inverso, contagem = np.unique(h, axis=0, return_inverse=True, return_counts=True)
    k = min(k, len(unicos))
    rotulos = KMeans(k, n_init=10, random_state=semente).fit(unicos, sample_weight=contagem).labels_
    return rotulos[inverso.ravel()]


def etapa_consenso(df, ref):
    """Consenso das melhores soluções validadas, de algoritmos e conjuntos diferentes."""
    v = ler().query("etapa == 'validacao'").sort_values(["criterios_ok", "ari"], ascending=False)
    v = v[v.grupos.between(2, 8)]
    bases = v.drop_duplicates(["algoritmo", "conjunto"]).head(8)
    completas = [np.load(ROTULOS / f"{i}.npy") if (ROTULOS / f"{i}.npy").exists() else None for i in bases.id]
    configs = [como_config(c) for c in bases[CHAVES].to_dict("records")]
    for i, c in enumerate(configs):
        if completas[i] is None:
            completas[i] = Solucao(df, c).rotular(np.arange(len(df)), 0)
    matrizes = [np.load(ROTULOS / f"{i}_amostras.npy") for i in bases.id]
    originais = preparar(df).originais
    indicadores = np.column_stack([(m[:, None] == np.unique(m)[None]).astype(float) for m in completas])
    n, linhas_saida = len(df), []
    for k in range(3, 8):
        completa = rotulos_consenso(completas, np.arange(n), k, 0)
        ident = f"consenso{k}"
        np.save(ROTULOS / f"{ident}.npy", completa.astype(np.int8))
        linha = dict(configuracao("consenso", k, conjunto="vários"), id=ident, n_variaveis=len(originais.columns),
                     **cr.estruturais(ref, originais, completa), **cr.internas(indicadores, completa))
        aris, jaccards = [], []
        matriz = np.full((AMOSTRAS, n), -2, np.int8)
        for r in range(AMOSTRAS):
            linhas = subamostra(n, r)
            rotulos = rotulos_consenso([m[r] for m in matrizes], linhas, k, r)
            matriz[r, linhas] = rotulos
            aris.append(cr.ari(completa[linhas], rotulos))
            jaccards.append(cr.jaccard_por_grupo(completa[linhas], rotulos))
        np.save(ROTULOS / f"{ident}_amostras.npy", matriz)
        por_grupo = pd.DataFrame(jaccards).mean()
        linha.update(ari=float(np.mean(aris)), ari_desvio=float(np.std(aris)), jaccard_min=float(por_grupo.min()),
                     jaccard=json.dumps({int(g): round(float(j), 3) for g, j in por_grupo.items()}),
                     repeticoes=AMOSTRAS,
                     ari_sementes=float(np.mean([cr.ari(completa, rotulos_consenso(completas, np.arange(n), k, s))
                                                 for s in range(1, SEMENTES + 1)])))
        linhas_saida.append(aprovar(linha))
    gravar("consenso", linhas_saida)
    avisar("consenso (bases: " + ", ".join(f"{b.algoritmo}/{b.conjunto}" for b in bases.itertuples()) + "): "
           + "; ".join(f"k={l['k']} ARI {l['ari']:.2f} critérios {l['criterios_ok']}/9" for l in linhas_saida))


def escolher(t: pd.DataFrame | None = None):
    """Aplica a regra de escolha. Devolve (linha escolhida, True) ou (melhor reprovado, False)."""
    t = ler() if t is None else t
    v = t[t.etapa.isin(["validacao", "consenso"])].copy()
    aprovados = v[v.aprovado.astype(bool)]
    if len(aprovados):
        equivalentes = aprovados[aprovados.ari > aprovados.ari.max() - 0.05].copy()
        equivalentes["simplicidade"] = equivalentes.algoritmo.map(SIMPLICIDADE)
        return equivalentes.sort_values(["simplicidade", "n_variaveis", "grupos", "ari"],
                                        ascending=[True, True, True, False]).iloc[0], True
    return v.sort_values(["criterios_ok", "ari"], ascending=False).iloc[0], False




def sintetico(df: pd.DataFrame, semente: int) -> pd.DataFrame:
    """Dados sem grupos: cópula gaussiana com as mesmas marginais, correlação de postos e ausências."""
    from scipy.stats import norm

    colunas = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]
    valores = df[colunas].to_numpy(float)
    n = len(df)
    ordenavel = np.where(np.isnan(valores), -np.inf, valores)  # o ausente fica no início da ordem
    rng = np.random.RandomState(semente)
    postos = np.column_stack([pd.Series(ordenavel[:, j]).rank(method="average") for j in range(len(colunas))])
    z = norm.ppf((postos - 0.5) / n)
    amostra = rng.multivariate_normal(np.zeros(len(colunas)), np.corrcoef(z.T), size=n, check_valid="ignore")
    saida = df.copy()
    for j, c in enumerate(colunas):
        ordem = valores[np.argsort(ordenavel[:, j], kind="stable"), j]
        saida[c] = ordem[np.clip((norm.cdf(amostra[:, j]) * n).astype(int), 0, n - 1)]
    return saida


def medir_nulo(df, c, semente) -> dict:
    dados = sintetico(df, semente) if semente >= 0 else df
    sol = Solucao(dados, c)
    completa = sol.rotular(np.arange(len(df)), 0)
    medidas, _ = estabilidade(sol, completa, 10)
    return {"semente": semente, "ari": medidas["ari"], **cr.internas(sol.rep.x, completa)}


def etapa_nulo(df, ref):
    linha, aprovado = escolher()
    if linha.algoritmo == "consenso":
        t = ler().query("etapa == 'validacao'").sort_values(["criterios_ok", "ari"], ascending=False)
        linha = t.iloc[0]
    c = como_config(linha)
    medidas = Parallel(n_jobs=PROCESSOS)(delayed(medir_nulo)(df, c, s) for s in range(-1, 20))
    pd.DataFrame(medidas).assign(id=linha.id).to_csv(SAIDA / "nulo.csv", index=False)
    real, nulos = medidas[0], pd.DataFrame(medidas[1:])
    avisar(f"referência sem grupos (20 amostras): ARI real {real['ari']:.2f} contra {nulos.ari.mean():.2f} "
           f"(máx {nulos.ari.max():.2f}); silhouette real {real['silhouette']:.2f} contra "
           f"{nulos.silhouette.mean():.2f} (máx {nulos.silhouette.max():.2f})")


def etapa_importancia(df, ref):
    """Modelo substituto (permutação e SHAP), ablação por bloco e por variável."""
    import shap
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    linha, aprovado = escolher()
    completa = np.load(ROTULOS / f"{linha.id}.npy") if (ROTULOS / f"{linha.id}.npy").exists() else None
    if linha.algoritmo == "consenso":
        linha = ler().query("etapa == 'validacao'").sort_values(["criterios_ok", "ari"], ascending=False).iloc[0]
        avisar("importância por ablação calculada na melhor solução individual")
    c = como_config(linha)
    sol = Solucao(df, c)
    if completa is None or c["algoritmo"] != "consenso":
        completa = sol.rotular(np.arange(len(df)), 0)

    x, y = sol.rep.originais, completa
    validos = y >= 0
    xt, xv, yt, yv = train_test_split(x[validos], y[validos], test_size=0.3, stratify=y[validos], random_state=0)
    floresta = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0,
                                      n_jobs=PROCESSOS).fit(xt, yt)
    perm = permutation_importance(floresta, xv, yv, scoring="balanced_accuracy", n_repeats=10, random_state=0)
    amostra = xv.sample(min(600, len(xv)), random_state=0)
    valores = shap.TreeExplainer(floresta).shap_values(amostra, check_additivity=False)
    absoluto = np.abs(np.asarray(valores))
    eixo = [i for i, s in enumerate(absoluto.shape) if s != x.shape[1]]
    importancia = pd.DataFrame({"variavel": x.columns, "permutacao": perm.importances_mean,
                                "shap": absoluto.mean(axis=tuple(eixo))})
    importancia.assign(id=linha.id).to_csv(SAIDA / "importancia.csv", index=False)

    blocos = {"carteira": ["linhas_vigentes", "tempo_casa_anos", "assinou_12m"], "valor": ["mrr"],
              "suporte": ["tickets_por_contrato", "pct_tickets_admin", "variacao_tickets_6m",
                          "pct_alta_prioridade"],
              "satisfação": ["sat_suporte", "sat_relacional"]}
    if c["conjunto"] == "V4":
        from juntaai.analise.clientes import CANDIDATAS
        blocos = {b: v for b, v in CANDIDATAS.items()}
    remocoes = [("bloco", nome, vs) for nome, vs in blocos.items()]
    remocoes += [("variável", v, [v]) for v in sol.rep.variaveis]
    linhas = []
    for nivel, nome, vs in remocoes:
        if not set(vs) & set(sol.rep.variaveis):
            continue
        outra = Solucao(df, c, sem=vs).rotular(np.arange(len(df)), 0)
        linhas.append({"nivel": nivel, "removido": nome, "ari_com_completa": cr.ari(completa, outra)})
    pd.DataFrame(linhas).assign(id=linha.id).to_csv(SAIDA / "ablacao.csv", index=False)
    avisar("importância e ablação concluídas; maiores por permutação: "
           + ", ".join(importancia.nlargest(4, "permutacao").variavel))


ETAPAS = {"referencias": etapa_referencias, "triagem": etapa_triagem, "algoritmos": etapa_algoritmos,
          "hiper": etapa_hiper, "validacao": etapa_validacao, "consenso": etapa_consenso,
          "nulo": etapa_nulo, "importancia": etapa_importancia}


def main() -> None:
    ROTULOS.mkdir(parents=True, exist_ok=True)
    df = carregar()
    ref = cr.Referencias(df)
    for nome in sys.argv[1:] or ETAPAS:
        ETAPAS[nome](df, ref)


if __name__ == "__main__":
    main()
