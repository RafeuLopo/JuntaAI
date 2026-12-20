"""Testes do cache com validade."""

from juntaai.api.cache import CacheComValidade


class Relogio:
    def __init__(self):
        self.agora = 0.0

    def __call__(self):
        return self.agora


def test_entrada_vale_ate_o_fim_do_prazo():
    relogio = Relogio()
    cache = CacheComValidade(validade=10, relogio=relogio)
    cache.guardar("a", 1)
    relogio.agora = 9.9
    assert cache.obter("a") == 1
    relogio.agora = 10
    assert cache.obter("a") is None


def test_guardar_de_novo_renova_o_prazo_e_o_limite_descarta_as_mais_antigas():
    relogio = Relogio()
    cache = CacheComValidade(validade=10, maximo=2, relogio=relogio)
    cache.guardar("a", 1)
    relogio.agora = 8
    cache.guardar("a", 2)
    relogio.agora = 15
    assert cache.obter("a") == 2
    cache.guardar("b", 3)
    cache.guardar("c", 4)
    assert cache.obter("a") is None and cache.obter("b") == 3 and cache.obter("c") == 4
