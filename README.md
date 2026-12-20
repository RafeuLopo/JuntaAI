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

## Resultados

**Os seis perfis separam os clientes por receita e uso do atendimento, mas não por satisfação.** A comparação usa só
o que não entrou na formação dos grupos; o efeito vai de 0 (nenhuma diferença) a 1.

| O que foi comparado | Entre perfis | Entre grupos formados só pelo porte |
|---|---|---|
| MRR | 0,27 | 0,06 |
| Tickets por contrato | 0,21 | 0,12 |
| Tickets em 12 meses | 0,34 | 0,38 |
| Nota de suporte | menos de 0,01 | menos de 0,01 |
| Nota relacional | menos de 0,01 | menos de 0,01 |

- **Receita:** o MRR mediano vai de 77, em *SaaS de poucas linhas*, a 779, em *concentrado em serviços*. O perfil
  explica bem mais essa diferença que o porte do cliente.
- **Atendimento:** os perfis diferem no volume de tickets, tanto quanto o porte, e mais que ele nos tickets por
  contrato.
- **Satisfação:** nenhum par de perfis tem diferença relevante nas notas. As notas existem para menos da metade dos
  clientes.

Os testes e a comparação par a par estão em
[`notebooks/05_validacao_estatistica.ipynb`](notebooks/05_validacao_estatistica.ipynb).

A camada gold guarda o perfil de cada cliente em `gold.perfil_contratacao` e o modelo ajustado em
`gold.modelo_escala` e `gold.modelo_centros`.

## Entregas

- **Plataforma web:** carteira com filtros e exportação, ficha de cada cliente e classificação de uma contratação
  nova ou simulada nos seis perfis e simulador de LTV por perfil, com retenção e prazo à escolha. A API que a atende
  é documentada em `/docs`. A leitura de cliente e de perfil é redigida pela API do
  [Groq](https://console.groq.com), com a chave em `GROQ_API_KEY` (os dados da ficha são enviados ao serviço). O
  código escolhe os destaques e as ações sugeridas; o modelo só escreve a manchete e a leitura. Os modelos, em ordem de preferência, ficam em
  `JUNTAAI_MODELO` (separados por vírgula); quando a cota diária de um acaba, o pedido segue para o próximo. Um botão
  no canto da página abre o assistente, que responde perguntas sobre perfis, clientes, tickets e LTV a partir de
  consultas à base. Sem a chave, o resumo é montado por regras e o assistente fica indisponível.
- **Relatório Power BI:** jornada do cliente por perfil, os perfis lado a lado e o LTV simulado.

O LTV é uma simulação: receita recorrente projetada por 36 meses com retenção anual suposta de 70%, 80% ou 90%.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/juntaai/` | código do pipeline e dos experimentos de agrupamento |
| `src/juntaai/api/` | API e página web da plataforma |
| `src/juntaai/powerbi/` | gerador do relatório |
| `notebooks/` | diagnóstico, exploração, escolha dos grupos, perfis e validação estatística |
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
