"""Algoritmos de agrupamento sob uma mesma assinatura: ``ajustar(algoritmo, representacao, idx, k, semente)``.

Devolvem um rótulo inteiro por linha de ``idx``; -1 é ruído (HDBSCAN).
"""

import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans, kmeans_plusplus
from sklearn.mixture import GaussianMixture

from juntaai.experimentos.representacao import Representacao

warnings.filterwarnings("ignore")


def kpod(x: np.ndarray, k: int, semente: int, n_init: int = 4, max_iter: int = 100) -> np.ndarray:
    """K-Means com dados ausentes (k-POD): distâncias e centroides usam só os valores observados."""
    obs = ~np.isnan(x)
    x0 = np.where(obs, x, 0.0)
    cheio = np.where(obs, x, np.nanmean(x, axis=0))  # só para sortear os centros iniciais
    rng = np.random.RandomState(semente)
    melhor, menor = None, np.inf
    for _ in range(n_init):
        centros, _ = kmeans_plusplus(cheio, k, random_state=rng)
        rotulos = None
        for _ in range(max_iter):
            d = (x0**2).sum(1)[:, None] - 2 * x0 @ centros.T + obs @ (centros**2).T
            novos = d.argmin(1)
            if rotulos is not None and np.array_equal(novos, rotulos):
                break
            rotulos = novos
            h = np.eye(k)[rotulos]
            contagem = h.T @ obs
            centros = np.where(contagem > 0, (h.T @ x0) / np.maximum(contagem, 1), centros)
        inercia = d[np.arange(len(x)), rotulos].sum()
        if inercia < menor:
            melhor, menor = rotulos, inercia
    return melhor


def kprototipos(num: np.ndarray, cat: np.ndarray, k: int, semente: int, n_init: int = 4) -> np.ndarray:
    """K-prototypes (Huang): euclidiana quadrada nas numéricas mais gamma vezes as categorias diferentes."""
    num = np.nan_to_num(num)
    gamma = 0.5 * num.std(0).mean() if num.shape[1] else 1.0
    onehot = [(cat[:, [j]] == np.arange(cat[:, j].max() + 1)).astype(float) for j in range(cat.shape[1])]
    rng = np.random.RandomState(semente)
    melhor, menor = None, np.inf
    for _ in range(n_init):
        inicio = rng.choice(len(num), k, replace=False)
        centros, modas = num[inicio], [h[inicio] for h in onehot]
        rotulos = None
        for _ in range(100):
            d = ((num**2).sum(1)[:, None] - 2 * num @ centros.T + (centros**2).sum(1)[None, :])
            for h, moda in zip(onehot, modas):
                d = d + gamma * (1 - h @ moda.T)
            novos = d.argmin(1)
            if rotulos is not None and np.array_equal(novos, rotulos):
                break
            rotulos = novos
            grupos = np.eye(k)[rotulos]
            n = grupos.sum(0)
            centros = np.where(n[:, None] > 0, grupos.T @ num / np.maximum(n, 1)[:, None], centros)
            modas = [np.eye(h.shape[1])[(grupos.T @ h).argmax(1)] for h in onehot]
        custo = d[np.arange(len(num)), rotulos].sum()
        if custo < menor:
            melhor, menor = rotulos, custo
    return melhor


def gower(num: np.ndarray, cat: np.ndarray) -> np.ndarray:
    """Matriz de dissimilaridade de Gower; pares com valor ausente saem do denominador."""
    n = len(num)
    soma = np.zeros((n, n), np.float32)
    peso = np.zeros((n, n), np.float32)
    for j in range(num.shape[1]):
        v = num[:, j].astype(np.float32)
        obs = ~np.isnan(v)
        amplitude = np.nanmax(v) - np.nanmin(v) or 1
        v = np.nan_to_num(v)
        par = obs[:, None] & obs[None, :]
        soma += np.abs(v[:, None] - v[None, :]) / amplitude * par
        peso += par
    for j in range(cat.shape[1]):
        soma += cat[:, j][:, None] != cat[:, j][None, :]
        peso += 1
    soma /= np.maximum(peso, 1)
    return soma


def pam(d: np.ndarray, k: int, semente: int, n_init: int = 3) -> np.ndarray:
    """K-medoids por alternância sobre uma matriz de dissimilaridade."""
    rng = np.random.RandomState(semente)
    melhor, menor = None, np.inf
    for _ in range(n_init):
        medoides = [rng.randint(len(d))]
        for _ in range(k - 1):
            p = d[medoides].min(0).astype(float) ** 2
            medoides.append(rng.choice(len(d), p=p / p.sum()))
        for _ in range(50):
            rotulos = d[medoides].argmin(0)
            novos = []
            for g in range(k):
                membros = np.flatnonzero(rotulos == g)
                novos.append(medoides[g] if not len(membros)
                             else membros[d[np.ix_(membros, membros)].sum(0).argmin()])
            if novos == medoides:
                break
            medoides = novos
        custo = d[medoides].min(0).sum()
        if custo < menor:
            melhor, menor = d[medoides].argmin(0), custo
    return melhor


def classes_latentes(num: np.ndarray, cat: np.ndarray, k: int, semente: int, n_init: int = 3,
                     piso: float = 1e-2, max_iter: int = 100) -> np.ndarray:
    """Mistura com independência condicional, ajustada por EM.

    Numéricas seguem gaussianas e entram na verossimilhança só quando observadas; categóricas seguem
    multinomiais. O piso de variância evita componentes degenerados.
    """
    obs = ~np.isnan(num)
    x = np.where(obs, num, 0.0)
    onehot = [(cat[:, [j]] == np.arange(cat[:, j].max() + 1)).astype(float) for j in range(cat.shape[1])]
    cheio = np.column_stack([np.where(obs, num, np.nanmean(num, axis=0)), *onehot])
    rng = np.random.RandomState(semente)
    melhor, maior = None, -np.inf
    for _ in range(n_init):
        # início por um K-Means de uma única tentativa, para não começar de classes indistintas
        resp = np.eye(k)[KMeans(k, n_init=1, random_state=rng).fit_predict(cheio)]
        anterior = -np.inf
        for _ in range(max_iter):
            peso = resp.sum(0) + 1e-9
            logp = np.tile(np.log(peso / peso.sum()), (len(x), 1))
            n_obs = resp.T @ obs + 1e-9
            media = (resp.T @ x) / n_obs
            var = np.maximum((resp.T @ x**2) / n_obs - media**2, piso)
            logp -= 0.5 * ((x**2) @ (1 / var).T - 2 * x @ (media / var).T + obs @ (media**2 / var).T
                           + obs @ np.log(2 * np.pi * var).T)
            for h in onehot:
                prob = (resp.T @ h + 1e-3) / (peso[:, None] + 1e-3 * h.shape[1])
                logp += h @ np.log(prob).T
            topo = logp.max(1, keepdims=True)
            expo = np.exp(logp - topo)
            resp = expo / expo.sum(1, keepdims=True)
            atual = float((topo.ravel() + np.log(expo.sum(1))).sum())
            if atual - anterior < 1e-4 * len(x):
                break
            anterior = atual
        if atual > maior:
            melhor, maior = resp.argmax(1), atual
    return melhor


def ajustar(algoritmo: str, rep: Representacao, idx: np.ndarray, k: int, semente: int,
            params: dict | None = None, cache: dict | None = None) -> np.ndarray:
    p = params or {}
    x = rep.x[idx]
    if algoritmo == "kmeans":
        if np.isnan(x).any():
            return kpod(x, k, semente, n_init=p.get("n_init", 4))
        return KMeans(k, n_init=p.get("n_init", 4), random_state=semente).fit_predict(x)
    if algoritmo == "gmm":
        if rep.tipo == "num":
            return classes_latentes(rep.num[idx], rep.cat[idx], k, semente)
        cov = p.get("covariancia", "full")
        return GaussianMixture(k, covariance_type=cov, reg_covar=p.get("reg", 1e-2), n_init=2,
                               random_state=semente).fit(x).predict(x)
    if algoritmo == "classes_latentes":
        return classes_latentes(rep.num[idx], rep.cat[idx], k, semente)
    if algoritmo == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(x)
    if algoritmo == "medio":
        return fcluster(linkage(x, method="average"), k, criterion="maxclust") - 1
    if algoritmo == "kprototipos":
        return kprototipos(rep.num[idx], rep.cat[idx], k, semente)
    if algoritmo == "gower_pam":
        if cache is None:
            cache = {}
        if "gower" not in cache:
            cache["gower"] = gower(rep.num, rep.cat)
        d = cache["gower"] if len(idx) == len(rep.x) else cache["gower"][np.ix_(idx, idx)]
        return pam(d, k, semente)
    if algoritmo in ("hdbscan", "umap_hdbscan"):
        if algoritmo == "umap_hdbscan":
            import umap

            x = umap.UMAP(n_neighbors=p.get("vizinhos", 30), min_dist=0.0, n_components=p.get("dim", 5),
                          random_state=semente).fit_transform(x)
        return HDBSCAN(min_cluster_size=p.get("min_grupo", 300), min_samples=p.get("min_amostras", 25),
                       cluster_selection_method=p.get("selecao", "eom")).fit_predict(x)
    raise ValueError(algoritmo)
