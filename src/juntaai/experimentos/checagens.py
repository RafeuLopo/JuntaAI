"""Checagens das soluções de carteira: referência sem grupos com restrições e teste no tempo.

Lê os resultados de ``juntaai.experimentos.carteira`` (rodar antes). Com ``PYTHONPATH=src``:
    python -m juntaai.experimentos.checagens

Saídas em ``data/experimentos/checagens/``.
"""

import shutil

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from juntaai.analise.clientes import CORTE
from juntaai.experimentos import carteira as ct
from juntaai.experimentos import criterios as cr
from juntaai.experimentos import comum
from juntaai.experimentos.carteira import agrupar
from juntaai.transformacao.silver import BANCO

SAIDA = comum.SAIDA / "checagens"
CORTE_PASSADO = CORTE.replace(year=CORTE.year - 1)
# variante -> identificador da solução escolhida
ESCOLHIDAS = {"A": "A-P3-robusta-True-0.0-kmeans---6", "B": "B-P3-robusta-True-0.0-kmeans---5"}
FAMILIAS = ["pct_saas", "pct_licenca_manutencao", "pct_cloud", "pct_complementar"]
AMOSTRAS_NULO = 50
AMOSTRAS_ARI = 20
CONTRATO_VALIDO = "situacao IS NOT NULL AND situacao <> 'GRATUITO'"


def configuracao(variante: str) -> dict:
    aval = pd.read_csv(ct.SAIDA / "avaliacoes.csv")
    return ct.como_config(aval[aval.id == ESCOLHIDAS[variante]].iloc[0])


def estratos(df: pd.DataFrame, variante: str) -> pd.Series:
    linhas = pd.cut(df.linhas_vigentes, [0, 1, 2, 3, 4, 6, np.inf], labels=False)
    chave = [linhas, pd.qcut(df.tempo_casa_anos.rank(method="first"), 3, labels=False)]
    if variante == "B":
        chave.append(pd.qcut(df.mrr.rank(method="first"), 3, labels=False))
    return pd.Series(list(zip(*chave)), index=df.index)


def composicao_sem_grupos(df: pd.DataFrame, estrato: pd.Series, semente: int) -> pd.DataFrame:
    """Sorteia a composição dentro de cada estrato, mantendo as famílias somando 1 e limitadas às linhas.

    Linhas, tempo de casa e MRR de cada cliente são mantidos.
    """
    colunas = FAMILIAS + ["outras", "pct_servicos"]
    real = df.assign(outras=(1 - df[FAMILIAS].sum(axis=1)).clip(lower=0).round(9))[colunas]
    rng = np.random.default_rng(semente)
    saida = df.copy()
    for _, idx in estrato.groupby(estrato).groups.items():
        parte = real.loc[idx]
        n = len(parte)
        z = norm.ppf((parte.rank() - 0.5) / n)
        with np.errstate(invalid="ignore", divide="ignore"):
            correlacao = np.atleast_2d(np.nan_to_num(np.corrcoef(z, rowvar=False))) if n > 1 else np.eye(len(colunas))
        np.fill_diagonal(correlacao, 1)
        sorteio = rng.multivariate_normal(np.zeros(len(colunas)), correlacao, n, method="eigh")
        u = norm.cdf(sorteio)
        novo = np.column_stack([np.quantile(parte[c], u[:, j], method="inverted_cdf")
                                for j, c in enumerate(colunas)])
        partes, z_partes = novo[:, :5].copy(), sorteio[:, :5]
        limite = df.loc[idx, "linhas_vigentes"].to_numpy(int)
        for i in range(n):
            if partes[i].sum() == 0:
                partes[i, np.argmax(z_partes[i])] = 1
            # mantém no máximo uma família por linha, as de maior participação
            ordem = np.lexsort((z_partes[i], partes[i]))[::-1]
            partes[i, ordem[limite[i]:]] = 0
        partes /= partes.sum(axis=1, keepdims=True)
        saida.loc[idx, FAMILIAS] = partes[:, :4]
        saida.loc[idx, "pct_servicos"] = novo[:, 5]
    return saida


def medir(originais: pd.DataFrame, c: dict) -> dict:
    """Silhouette e ARI médio de subamostras para uma tabela de variáveis."""
    x = ct.matriz(originais, c)
    completa = agrupar(x, c, 0)
    aris = []
    for r in range(AMOSTRAS_ARI):
        linhas = comum.subamostra(len(x), r)
        aris.append(cr.ari(completa[linhas], agrupar(x[linhas], c, r)))
    return {"silhouette": float(cr.internas(x, completa)["silhouette"]), "ari": float(np.mean(aris))}


def medir_sem_grupos(df, estrato, c, semente) -> dict:
    dados = composicao_sem_grupos(df, estrato, semente)
    zeros = {f"zero_{v}": float((dados[v] == 0).mean()) for v in ct.COMPOSICAO}
    return {"amostra": semente, **medir(dados[ct.variaveis(c)].astype(float), c), **zeros}


def reaparecimento(publicos: dict) -> pd.DataFrame:
    """Maior Jaccard de cada grupo das escolhidas com um grupo de cada outra solução aprovada."""
    aval = pd.read_csv(ct.SAIDA / "avaliacoes.csv")

    def rotulos(i):
        return pd.Series(np.load(ct.ROTULOS / f"{i}.npy"), index=publicos[i[0]].index)

    linhas = []
    for variante, escolhida in ESCOLHIDAS.items():
        base = rotulos(escolhida)
        for outra in aval[aval.aprovado.astype(bool)].id:
            if outra == escolhida:
                continue
            o = rotulos(outra)
            comuns = base.index.intersection(o.index)
            tabela = pd.crosstab(base.loc[comuns], o.loc[comuns])
            uniao = np.add.outer(tabela.sum(axis=1).to_numpy(), tabela.sum(axis=0).to_numpy()) - tabela.to_numpy()
            for g, j in zip(tabela.index, (tabela.to_numpy() / uniao).max(axis=1)):
                linhas.append({"solucao": escolhida, "grupo": f"G{g + 1}", "outra": outra, "jaccard": float(j)})
    return pd.DataFrame(linhas)


def carteira_no_passado(sobreviventes: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Variáveis de P3 com os contratos assinados até o corte passado e o que se assinou no ano seguinte."""
    familias = ", ".join(f"avg(coalesce({e}, false)::INT) AS {n}" for n, e in ct.FAMILIAS.items())
    filtro = f"{CONTRATO_VALIDO}" + (" AND vigente" if sobreviventes else "")
    with duckdb.connect(str(BANCO), read_only=True) as con:
        df = con.execute(f"""
            WITH antes AS (
                SELECT * FROM silver.contratos WHERE data_assinatura <= DATE '{CORTE_PASSADO}' AND {filtro}
            ),
            base AS (
                SELECT cliente_id,
                       count(*) AS contratos_vigentes,
                       count(DISTINCT linha_receita) AS linhas_vigentes,
                       date_diff('day', min(data_assinatura), DATE '{CORTE_PASSADO}') / 365.25 AS tempo_casa_anos,
                       avg(coalesce({ct.MODALIDADES['pct_servicos']}, false)::INT) AS pct_servicos,
                       {familias}
                FROM antes GROUP BY 1
                HAVING bool_or(valor_total > 0 AND segmento IS DISTINCT FROM 'TOTVS')
            ),
            depois AS (
                SELECT cliente_id, linha_receita FROM silver.contratos
                WHERE data_assinatura > DATE '{CORTE_PASSADO}' AND data_assinatura <= DATE '{CORTE}'
                      AND {CONTRATO_VALIDO}
            ),
            resultado AS (
                SELECT d.cliente_id,
                       true AS assinou,
                       bool_or(a.linha_receita IS NULL AND d.linha_receita IS NOT NULL) AS linha_nova
                FROM depois d
                LEFT JOIN (SELECT DISTINCT cliente_id, linha_receita FROM antes) a
                  USING (cliente_id, linha_receita)
                GROUP BY 1
            )
            SELECT base.*, coalesce(assinou, false) AS assinou, coalesce(linha_nova, false) AS linha_nova
            FROM base LEFT JOIN resultado USING (cliente_id) ORDER BY cliente_id""").df()
        novas = con.execute(f"""
            SELECT DISTINCT d.cliente_id, d.linha_receita FROM silver.contratos d
            WHERE d.data_assinatura > DATE '{CORTE_PASSADO}' AND d.data_assinatura <= DATE '{CORTE}'
              AND {CONTRATO_VALIDO} AND d.linha_receita IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM silver.contratos a WHERE a.cliente_id = d.cliente_id
                              AND a.linha_receita = d.linha_receita
                              AND a.data_assinatura <= DATE '{CORTE_PASSADO}' AND {filtro})""").df()
    df = df.set_index("cliente_id")
    return df, novas[novas.cliente_id.isin(df.index)]


def taxas_fora_da_parte(segmento: np.ndarray, y: np.ndarray) -> np.ndarray:
    nota = np.zeros(len(y))
    for treino, teste in StratifiedKFold(5, shuffle=True, random_state=0).split(segmento, y):
        taxa = pd.Series(y[treino]).groupby(segmento[treino]).mean()
        nota[teste] = pd.Series(segmento[teste]).map(taxa).fillna(y[treino].mean())
    return nota


def auc_por_porte(nota: np.ndarray, y: np.ndarray, porte: np.ndarray) -> float:
    soma = peso = 0.0
    for p in np.unique(porte):
        m = porte == p
        if y[m].min() != y[m].max():
            soma += m.sum() * roc_auc_score(y[m], nota[m])
            peso += m.sum()
    return soma / peso


def comparar(notas: dict, y: np.ndarray, porte: np.ndarray, reamostras: int = 1000) -> list[dict]:
    rng = np.random.default_rng(0)
    sorteios = [rng.integers(0, len(y), len(y)) for _ in range(reamostras)]
    boot = {nome: np.array([auc_por_porte(n[s], y[s], porte[s]) for s in sorteios]) for nome, n in notas.items()}
    linhas = []
    for nome, n in notas.items():
        linha = {"segmentacao": nome, "auc": auc_por_porte(n, y, porte), "auc_total": roc_auc_score(y, n)}
        if nome != "grupos":
            dif = boot["grupos"] - boot[nome]
            linha.update(dif_grupos=auc_por_porte(notas["grupos"], y, porte) - linha["auc"],
                         dif_baixo=float(np.quantile(dif, 0.025)), dif_alto=float(np.quantile(dif, 0.975)))
        linhas.append(linha)
    return linhas


def teste_no_tempo(nome: str, atual: pd.Series) -> dict:
    df, novas = carteira_no_passado(nome == "sobreviventes")
    c = configuracao("A")
    originais = df[ct.variaveis(c)].astype(float)
    x = ct.matriz(originais, c)
    grupos = agrupar(x, c, 0)
    filtro = DecisionTreeClassifier(max_leaf_nodes=c["k"], random_state=0).fit(originais, grupos).apply(originais)
    porte = pd.qcut(df.contratos_vigentes.rank(method="first"), c["k"], labels=False).to_numpy()
    faixa = pd.qcut(df.contratos_vigentes.rank(method="first"), 3, labels=False).to_numpy()

    comparacao = []
    for desfecho in ("linha_nova", "assinou"):
        y = df[desfecho].to_numpy(int)
        notas = {n: taxas_fora_da_parte(s, y) for n, s in
                 [("grupos", grupos), ("filtro", filtro), ("porte", porte)]}
        comparacao += [dict(reconstrucao=nome, desfecho=desfecho, **linha)
                       for linha in comparar(notas, y, faixa)]

    g = pd.Series([f"G{i + 1}" for i in grupos], index=df.index)
    perfil = df.groupby(g)[ct.variaveis(c)].mean()
    perfil.insert(0, "clientes", g.value_counts())
    perfil["assinou_%"] = 100 * df.groupby(g).assinou.mean()
    perfil["linha_nova_%"] = 100 * df.groupby(g).linha_nova.mean()
    # grupo atual mais parecido, entre os clientes presentes nos dois cortes
    comuns = df.index.intersection(atual.index)
    tabela = pd.crosstab(g.loc[comuns], atual.loc[comuns])
    uniao = np.add.outer(tabela.sum(axis=1).to_numpy(), tabela.sum(axis=0).to_numpy()) - tabela.to_numpy()
    jaccard = pd.DataFrame(tabela.to_numpy() / uniao, index=tabela.index, columns=tabela.columns)
    perfil["grupo_atual"], perfil["jaccard_atual"] = jaccard.idxmax(axis=1), jaccard.max(axis=1)

    faixas = pd.Series(faixa, index=df.index).map({0: "poucos contratos", 1: "médio", 2: "muitos contratos"})
    por_porte = df.groupby([faixas, g])[["assinou", "linha_nova"]].agg(["mean", "size"])
    por_porte.columns = ["assinou", "n", "linha_nova", "n2"]
    por_porte = por_porte.drop(columns="n2").reset_index(names=["porte", "grupo"])

    n = g.value_counts()
    linhas_novas = (novas.assign(grupo=novas.cliente_id.map(g)).groupby(["grupo", "linha_receita"]).size()
                    .rename("clientes").reset_index())
    linhas_novas["%_do_grupo"] = 100 * linhas_novas.clientes / linhas_novas.grupo.map(n)
    linhas_novas = linhas_novas[linhas_novas.clientes >= 10].sort_values(
        ["grupo", "clientes", "linha_receita"], ascending=[True, False, True]).groupby("grupo").head(3)

    return {"comparacao": pd.DataFrame(comparacao), "perfil": perfil.reset_index(names="grupo").assign(
        reconstrucao=nome), "por_porte": por_porte.assign(reconstrucao=nome),
        "linhas_novas": linhas_novas.assign(reconstrucao=nome)}


def main() -> None:
    shutil.rmtree(SAIDA, ignore_errors=True)
    SAIDA.mkdir(parents=True)
    publicos = ct.carregar_publicos()

    nulos, reais = [], []
    with Parallel(n_jobs=comum.PROCESSOS) as paralelo:
        for variante, df in publicos.items():
            c = configuracao(variante)
            reais.append({"variante": variante, **medir(df[ct.variaveis(c)].astype(float), c),
                          **{f"zero_{v}": float((df[v] == 0).mean()) for v in ct.COMPOSICAO}})
            estrato = estratos(df, variante)
            medidas = paralelo(delayed(medir_sem_grupos)(df, estrato, c, s) for s in range(AMOSTRAS_NULO))
            nulos += [dict(variante=variante, **m) for m in medidas]
            comum.avisar(f"checagens: referência exigente da variante {variante} concluída")
    pd.DataFrame(reais).to_csv(SAIDA / "real.csv", index=False)
    pd.DataFrame(nulos).to_csv(SAIDA / "sem_grupos.csv", index=False)
    reaparecimento(publicos).to_csv(SAIDA / "reaparecimento.csv", index=False)

    atual = pd.Series(np.load(ct.ROTULOS / f"{ESCOLHIDAS['A']}.npy"), index=publicos["A"].index)
    atual = atual.map(lambda i: f"G{i + 1}")
    partes = [teste_no_tempo(nome, atual) for nome in ("todos", "sobreviventes")]
    for tabela in partes[0]:
        pd.concat([p[tabela] for p in partes]).to_csv(SAIDA / f"{tabela}.csv", index=False)
    comum.avisar("checagens: teste no tempo concluído")


if __name__ == "__main__":
    main()
