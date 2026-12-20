# Junta.AI

Perfil de clientes sobre a base fornecida pela TOTVS ao Enterprise Challenge 2025 da FIAP.

O projeto está sendo reconstruído. A versão original está em [`legacy/`](legacy/), apenas para consulta.

## Perfis de clientes

Seis perfis do que cada cliente tem contratado, sobre os clientes com contrato vigente e ao menos um contrato não
gratuito de valor positivo, fora do segmento `TOTVS` (10.378 clientes, com data de corte em 26/03/2025).

| Perfil | Clientes | MRR |
|---|---|---|
| SaaS de poucas linhas | 37% | 9% |
| Licença e manutenção | 26% | 25% |
| Carteira ampla e antiga | 15% | 25% |
| Recente com várias linhas | 9% | 14% |
| Software com serviços | 9% | 18% |
| Concentrado em serviços | 4% | 9% |

São uma segmentação construída, não grupos naturais. Como se chegou a ela está em
[`docs/experimentos.md`](docs/experimentos.md).

A camada gold guarda o perfil de cada cliente em `gold.perfil_contratacao` e o modelo ajustado em
`gold.modelo_escala` e `gold.modelo_centros`.

## Entregas

- **Plataforma web:** carteira com filtros e exportação, ficha de cada cliente e classificação de uma contratação
  nova ou simulada nos seis perfis. A API que a atende é documentada em `/docs`.
- **Relatório Power BI:** jornada do cliente por perfil, os perfis lado a lado e o LTV simulado.

O LTV é uma simulação: receita recorrente projetada por 36 meses com retenção anual suposta de 70%, 80% ou 90%.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/juntaai/` | código do pipeline e dos experimentos de agrupamento |
| `src/juntaai/api/` | API e página web da plataforma |
| `src/juntaai/powerbi/` | gerador do relatório |
| `notebooks/` | diagnóstico, exploração, escolha dos grupos e perfis |
| `docs/` | experimentos de agrupamento |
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

Depois da gold, a plataforma fica em http://localhost:8765 e o relatório é gerado em `data/powerbi/JuntaAI.pbip`
(abrir no Power BI Desktop e clicar em Atualizar):

```powershell
.venv\Scripts\python -m juntaai.api.app
.venv\Scripts\python -m juntaai.powerbi.gerar
```

Para refazer a escolha dos grupos (cerca de 10 minutos, resultados em `data/experimentos/`), necessário antes do
notebook 03:

```powershell
.venv\Scripts\python -m juntaai.experimentos.carteira
.venv\Scripts\python -m juntaai.experimentos.checagens
```

Depois, abra os notebooks de `notebooks/`, na ordem, usando o `.venv` como kernel.
