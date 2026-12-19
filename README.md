# Junta.AI

Segmentação de clientes para retenção, sobre a base fornecida pela TOTVS ao Enterprise Challenge 2025 da FIAP:
clusterização, comparação estatística dos grupos, LTV simulado, API e dashboard.

O projeto está sendo reconstruído. A versão original está em [`legacy/`](legacy/), apenas para consulta.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/juntaai/` | código do pipeline |
| `notebooks/` | análises |
| `docs/` | documentação |
| `legacy/` | versão original |
| `Dados/` | CSVs de origem (fora do Git) |
| `data/` | banco DuckDB gerado (fora do Git) |

## Como executar

Com os CSVs em `Dados/`, no PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\juntaai\ingestao\raw.py
.venv\Scripts\python src\juntaai\ingestao\bronze.py
.venv\Scripts\python src\juntaai\transformacao\silver.py
.venv\Scripts\python -m pytest
```

Depois, abra os notebooks de `notebooks/`, na ordem, usando o `.venv` como kernel.
