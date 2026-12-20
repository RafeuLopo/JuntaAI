# Junta.AI

Perfil de clientes sobre a base fornecida pela TOTVS ao Enterprise Challenge 2025 da FIAP.

O projeto está sendo reconstruído. A versão original está em [`legacy/`](legacy/), apenas para consulta.

## O que a camada gold entrega

| Tabela | Conteúdo |
|---|---|
| `gold.perfil_contratacao` | seis perfis do que o cliente tem contratado hoje (K-Means) |
| `gold.segmento_regra` | segmento por regras: sem interação, com atrito, alto valor ou demais |
| `gold.lista_recuperacao` | clientes com linha de receita recorrente perdida, ordenados por MRR |

Limites para a leitura:

- os perfis são cortes úteis da carteira, não grupos naturais;
- os dados não têm data de cancelamento, então não há modelo de churn nem score de risco;
- parte dos clientes não tem MRR e fica sem valor na lista.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/juntaai/` | código do pipeline e dos experimentos de agrupamento |
| `notebooks/` | análises |
| `tests/` | testes |
| `legacy/` | versão original |
| `Dados/` | CSVs de origem (fora do Git) |
| `data/` | banco DuckDB e resultados gerados (fora do Git) |

## Como executar

Com os CSVs em `Dados/`, no PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python src\juntaai\ingestao\raw.py
.venv\Scripts\python src\juntaai\ingestao\bronze.py
.venv\Scripts\python src\juntaai\transformacao\silver.py
.venv\Scripts\python -m juntaai.transformacao.gold
.venv\Scripts\python -m pytest
```

Para os experimentos de agrupamento (cerca de 1h30, resultados em `data/experimentos/`):

```powershell
.venv\Scripts\python -m juntaai.experimentos.executar
.venv\Scripts\python -m juntaai.experimentos.ausencia
.venv\Scripts\python -m juntaai.experimentos.produtos
.venv\Scripts\python -m juntaai.experimentos.atendimento
.venv\Scripts\python -m juntaai.experimentos.carteira
.venv\Scripts\python -m juntaai.experimentos.checagens
```

Depois, abra os notebooks de `notebooks/`, na ordem, usando o `.venv` como kernel.
