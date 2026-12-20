"""Cache em memória com prazo de validade, usado para não repetir pedidos ao modelo de linguagem.

Cada entrada vale por ``validade`` segundos. Quando o número de entradas passa de ``maximo``, saem as mais antigas.
O conteúdo se perde quando o processo termina. A validade padrão, em horas, vem da variável de ambiente
``JUNTAAI_CACHE_HORAS``.
"""

import os
import time
from collections import OrderedDict
from threading import Lock

HORAS_DE_VALIDADE = float(os.environ.get("JUNTAAI_CACHE_HORAS", 24))


class CacheComValidade:
    def __init__(self, validade: float = 3600 * HORAS_DE_VALIDADE, maximo: int = 1000, relogio=time.monotonic):
        self._validade, self._maximo, self._relogio = validade, maximo, relogio
        self._entradas: OrderedDict = OrderedDict()
        self._trava = Lock()

    def obter(self, chave):
        """Valor guardado para ``chave``, ou ``None`` se não há ou se o prazo acabou."""
        with self._trava:
            entrada = self._entradas.get(chave)
            if entrada is None:
                return None
            if self._relogio() >= entrada[0]:
                del self._entradas[chave]
                return None
            return entrada[1]

    def guardar(self, chave, valor) -> None:
        with self._trava:
            self._entradas.pop(chave, None)
            self._entradas[chave] = (self._relogio() + self._validade, valor)
            while len(self._entradas) > self._maximo:
                self._entradas.popitem(last=False)
