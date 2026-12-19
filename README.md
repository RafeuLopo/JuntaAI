# Junta.AI

Análise de retenção de clientes sobre a base fornecida pela TOTVS ao Enterprise Challenge 2025 da FIAP:
score de risco, LTV, clusterização, comparação estatística dos grupos, API e dashboard.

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
```

Depois, abra `notebooks/01_diagnostico.ipynb` usando o `.venv` como kernel.
