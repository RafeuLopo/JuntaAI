"""Solução complementar: a composição de produtos também forma os grupos.

Acrescenta à representação da solução principal a participação de cada família nos contratos vigentes
(SaaS, licença e manutenção, demais) e a presença das principais linhas de receita. Usa só contratos vigentes,
sem informação de cancelamento. Os critérios são os mesmos; os resultados ficam em
``data/experimentos/complementar.csv`` e não entram na escolha principal.

Uso, a partir da raiz do projeto e com ``PYTHONPATH=src``:
    python -m juntaai.experimentos.produtos
"""

import dataclasses
import json

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from juntaai.experimentos import criterios as cr
from juntaai.experimentos import executar as ex
from juntaai.experimentos.ausencia import explicacao
from juntaai.experimentos.representacao import preparar
from juntaai.transformacao.silver import BANCO

LINHAS = {
    "linha_serie_t_licenca": "CDU TOTVS SERIE T",
    "linha_serie_t_saas": "SAAS SERIE T",
    "linha_intera_saas": "SAAS INTERA SOFTWARE",
    "linha_cloud": "CLOUD COMPUTING.",
    "linha_complementar": "SOFTWARE COMPLEMENTAR",
}
FAMILIAS = ["pct_saas", "pct_licenca_manutencao"]


def variaveis_de_produto(df: pd.DataFrame) -> pd.DataFrame:
    linhas = ", ".join(f"max((linha_receita = '{nome}')::INT) AS {coluna}" for coluna, nome in LINHAS.items())
    with duckdb.connect(str(BANCO), read_only=True) as con:
        p = con.execute(f"""
            SELECT cliente_id,
                   avg(coalesce(linha_receita LIKE 'SAAS%', false)::INT) AS pct_saas,
                   avg(coalesce(linha_receita LIKE 'CDU%' OR linha_receita LIKE 'SMS%', false)::INT)
                       AS pct_licenca_manutencao,
                   {linhas}
            FROM silver.contratos WHERE vigente GROUP BY 1""").df()
    return p.set_index("cliente_id").reindex(df.index).fillna(0).astype(float)


def preparar_com_produtos(produtos: pd.DataFrame):
    def montar(df, *args, **kwargs):
        rep = preparar(df, *args, **kwargs)
        extra = produtos.loc[df.index]
        num = np.column_stack([rep.num, extra[FAMILIAS].to_numpy()])
        cat = np.column_stack([rep.cat, extra[list(LINHAS)].to_numpy(int)]).astype(int)
        x = np.column_stack([rep.x, extra.to_numpy()])
        return dataclasses.replace(rep, x=x, num=num, cat=cat,
                                   originais=pd.concat([rep.originais, extra], axis=1),
                                   variaveis=rep.variaveis + list(extra.columns))

    return montar


def tarefa(funcao, df, ref, config, produtos):
    ex.preparar = preparar_com_produtos(produtos)  # vale só no processo desta tarefa
    return funcao(df, ref, config)


def main() -> None:
    df = ex.carregar()
    ref = cr.Referencias(df)
    produtos = variaveis_de_produto(df)
    principal, _ = ex.escolher()
    if principal.algoritmo in ("consenso", "regras"):
        t = ex.ler()
        principal = t[t.etapa == "validacao"].sort_values(["criterios_ok", "ari"], ascending=False).iloc[0]
    base_config = ex.como_config(principal)
    params = json.loads(base_config["params"])
    params.pop("covariancia", None)
    configs = [dict(base_config, algoritmo=a, k=k, pca=0.0, params=json.dumps(dict(params, produtos=1)))
               for a in ("kmeans", "gmm") for k in range(2, 9)]
    ex.avisar(f"complementar com produtos: {len(configs)} configurações sobre {base_config['conjunto']}/"
              f"{base_config['tipo']}/{base_config['desenho']}")
    triagem = pd.DataFrame(Parallel(n_jobs=ex.PROCESSOS)(
        delayed(tarefa)(ex.triar, df, ref, c, produtos) for c in configs))

    melhor = ex.pontuar(triagem)
    melhor = melhor[melhor.grupos.between(cr.LIMITES["k_min"], cr.LIMITES["k_max"])].iloc[0]
    config = ex.como_config(melhor)
    final = tarefa(ex.validar, df, ref, config, produtos)

    sol = ex.Solucao(df, config)
    rotulos = sol.rotular(np.arange(len(df)), 0)
    np.save(ex.ROTULOS / "complementar.npy", rotulos.astype(np.int8))
    so_produto = explicacao(produtos[list(LINHAS)].to_numpy(int), rotulos)
    final.update(ari_com_principal=cr.ari(np.load(ex.ROTULOS / f"{principal.id}.npy"), rotulos),
                 produto_acuracia_balanceada=so_produto["acuracia_balanceada"], produto_ami=so_produto["ami"],
                 principal=principal.id)
    pd.concat([triagem.assign(etapa="triagem"), pd.DataFrame([final]).assign(etapa="validacao")]) \
        .to_csv(ex.SAIDA / "complementar.csv", index=False)
    ex.avisar(f"complementar: {config['algoritmo']} k={config['k']}, {final['criterios_ok']}/9 critérios, "
              f"ARI {final['ari']:.2f}, Jaccard mín {final['jaccard_min']:.2f}; ARI com a solução principal "
              f"{final['ari_com_principal']:.2f}; só pelas linhas de produto, acurácia balanceada "
              f"{so_produto['acuracia_balanceada']:.2f}")


if __name__ == "__main__":
    main()
