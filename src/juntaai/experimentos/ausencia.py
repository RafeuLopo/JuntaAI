"""Quanto os grupos de uma solução são explicados só por ausências ou por categorias.

Para cada solução avaliada por completo, compara os grupos com duas partições triviais: o padrão de
indicadores de ausência (sem MRR, sem ticket, sem nota) e a combinação de todas as entradas discretas do
modelo. Cada padrão prevê o seu grupo mais frequente.

Uso, a partir da raiz do projeto e com ``PYTHONPATH=src``:
    python -m juntaai.experimentos.ausencia
"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, balanced_accuracy_score

from juntaai.experimentos import executar as ex
from juntaai.experimentos.representacao import base

AUSENCIAS = ["sem_mrr", "sem_ticket", "sem_sup", "sem_rel"]


def explicacao(chaves: np.ndarray, rotulos: np.ndarray) -> dict:
    """Acurácia, acurácia balanceada e informação mútua ajustada de ``chaves`` em relação aos grupos."""
    _, codigo = np.unique(chaves, axis=0, return_inverse=True)
    codigo = codigo.ravel()
    previsto = pd.Series(rotulos).groupby(codigo).agg(lambda s: s.mode().iat[0])[codigo].to_numpy()
    return {"padroes": int(codigo.max() + 1), "acuracia": float((previsto == rotulos).mean()),
            "acuracia_balanceada": float(balanced_accuracy_score(rotulos, previsto)),
            "ami": float(adjusted_mutual_info_score(rotulos, codigo))}


def medir(df: pd.DataFrame, linha) -> list[dict]:
    consenso = linha.algoritmo == "consenso"
    if consenso:
        rotulos = np.load(ex.ROTULOS / f"{linha.id}.npy").astype(int)
        discretas = None
    else:
        sol = ex.Solucao(df, ex.como_config(linha))
        rotulos = sol.rotular(np.arange(len(df)), 0)
        discretas = sol.rep.cat
    ausencias = base(df)[AUSENCIAS].to_numpy(int)
    partes = {"ausência": ausencias}
    if discretas is not None and discretas.shape[1]:
        partes["entradas discretas"] = discretas
    return [dict(id=linha.id, algoritmo=linha.algoritmo, conjunto=linha.conjunto, tipo=linha.tipo,
                 desenho=linha.desenho, k=linha.k, explicado_por=nome, **explicacao(chave, rotulos))
            for nome, chave in partes.items()]


def main() -> None:
    df = ex.carregar()
    t = ex.ler()
    linhas = [m for linha in t[t.etapa.isin(["validacao", "consenso"])].itertuples(index=False)
              for m in medir(df, pd.Series(linha._asdict()))]
    saida = pd.DataFrame(linhas)
    saida.to_csv(ex.SAIDA / "ausencia.csv", index=False)
    escolhida, _ = ex.escolher(t)
    da_escolhida = saida[saida.id == escolhida.id]
    ex.avisar("grupos explicados só por ausências/categorias (solução escolhida): " + "; ".join(
        f"{l.explicado_por}: acurácia {l.acuracia:.2f}, balanceada {l.acuracia_balanceada:.2f}, AMI {l.ami:.2f}"
        for l in da_escolhida.itertuples()))


if __name__ == "__main__":
    main()
