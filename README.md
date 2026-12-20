# Junta.AI

Segmentação de clientes por contratação, plataforma web e relatório Power BI, sobre a base fornecida pela TOTVS ao
Enterprise Challenge 2025 da FIAP. A versão original está em [`legacy/`](legacy/), apenas para consulta.

```
CSVs → DuckDB (raw → bronze → silver → gold) → perfis (K-Means) → plataforma web + API (FastAPI) e Power BI
```

## Arquitetura

Dois consumidores leem o mesmo resultado do pipeline: a plataforma web e o relatório Power BI.

| Componente | Código | Função |
|---|---|---|
| Página web | `api/web/index.html` | Página única: perfis, carteira, tickets, classificação, simulador de LTV e chat do assistente |
| API | `api/app.py` | Rotas FastAPI; recebe o repositório e a função de redação na criação, o que permite trocar o Groq nos testes |
| Repositório | `api/repositorio.py` | Carrega a base na subida e responde listas, fichas, tickets e classificações da memória |
| Destaques | `api/destaques.py` | Regras que comparam cliente e perfil e geram fatos, ações e peso |
| Redação | `api/ia.py` | Pede ao Groq manchete e leitura a partir da ficha, valida a resposta e troca de modelo quando a cota acaba |
| Assistente | `api/assistente.py` | O modelo escolhe uma consulta e seus parâmetros; o código a executa; o modelo escreve a resposta |
| Cache | `api/cache.py` | Guarda em memória os textos aprovados e as respostas do assistente |
| LTV | `analise/ltv.py` | Projeção de receita por retenção e prazo |
| Relatório | `powerbi/gerar.py` | Gera o projeto Power BI e os CSVs que ele lê |

Fluxo dos dados, da origem ao uso:

```text
Dados/*.csv
    │
    ▼
   raw ───► bronze ───► silver ───► gold
 (texto)    (views)     (tipado)    (perfis + modelo)
                           │             │
                           └──────┬──────┘
                                  ▼
                       indicadores.carregar
                                  │
              ┌───────────────────┴───────────────────┐
              ▼                                       ▼
        API (FastAPI)                           CSVs em data/powerbi/csv
              │                                       │
     ┌────────┼─────────────┐                         ▼
     ▼        ▼             ▼                  projeto Power BI
 consultas  LTV      destaques por regra
 e fichas                   │
                            ▼
                    ficha ──► Groq ──► validação ──► cache
                                           │
                                  recusada 3 vezes, sem chave
                                  ou serviço fora: texto por regras
```

- **Sem Groq:** se a chave faltar, o serviço falhar ou a validação recusar três respostas, o texto sai das regras.
- **Validação:** o código recusa número fora da ficha, número por extenso e termo interpretativo.
- **Estado:** a API não grava nada; ao reiniciar, a base é relida e o cache começa vazio.

## Pipeline de dados

Um único banco DuckDB (`data/juntaai.duckdb`), com um schema por camada. Cada etapa lê só a anterior e pode ser
reexecutada.

| Camada | Código | Resultado |
|---|---|---|
| raw | `ingestao/raw.py` | 25 tabelas, uma por CSV de `Dados/`; a telemetria vem em 11 partes |
| bronze | `ingestao/bronze.py` | 13 views, uma por fonte |
| silver | `transformacao/silver.py` | 13 tabelas limpas e tipadas |
| gold | `transformacao/gold.py` | `perfil_contratacao`, `modelo_escala` e `modelo_centros` |

### raw e bronze

- **raw:** cópia fiel dos CSVs. Converte de Windows-1252 para UTF-8 quando preciso, grava todas as colunas como texto
  e acrescenta `_arquivo` e `_carregado_em`.
- **bronze:** views sem cópia de dados. As partes de uma mesma fonte (`telemetria_1` a `_11`) são unidas com
  `UNION ALL BY NAME`.

### silver

- **Nomes:** `snake_case`; o código do cliente é sempre `cliente_id`, em maiúsculas e sem o sufixo de loja `00`.
- **Nulos:** texto vazio, `NULL` e `None` viram nulo.
- **Tipos:** conversão estrita; um valor fora do formato interrompe a carga.
- **Valores suspeitos:** mantidos e marcados em colunas próprias, como `valor_invalido`.
- **Duplicatas:** linhas idênticas são removidas, exceto na telemetria, que não tem identificador nem horário para
  distinguir repetição de erro.
- **Sem agregação nem filtro de clientes.**
- **Tabelas:** `contratos`, `contratacoes`, `clientes_desde`, `mrr`, `propostas`, `tickets`, `telemetria` e seis
  `nps_*` (aquisição, implantação, onboarding, produto, suporte e relacional). Em `contratos`, `vigente` marca os
  status ATIVO, FATURAR, SUSPENSO e PENDENTE.

### Tabela por cliente

`analise/clientes.py`. Calculada da silver a cada execução, sem ser gravada.

- **Universo:** 10.378 clientes com contrato vigente e ao menos um contrato não gratuito de valor positivo, fora do
  segmento `TOTVS`.
- **Janelas de tempo:** terminam na data de corte, 26/03/2025.
- **Ausência de dado:** contagens são zero quando o cliente não aparece na fonte; médias, proporções e recências são
  nulas quando não há o que medir.
- **Tickets:** os `deleted` são ignorados e cada `ticket_id` conta uma vez. As filas `CST - ...` são atendimento
  administrativo; as demais, de produto.

### gold

`modelo/perfis.py`: K-Means de 6 grupos.

- **Variáveis:** número de linhas de receita, tempo de casa e participação de cada tipo de contrato nos contratos
  vigentes.
- **Preparo:** `log1p` nas variáveis assimétricas, corte no percentil 99 e escala por mediana e intervalo interquartil.
- **Classificação sem reajuste:** a escala e os centros ficam na gold, então clientes novos e contratações simuladas
  são medidos na mesma escala.
- **Nomes dos perfis:** vêm das médias de cada grupo, não da numeração do algoritmo.

### Consumo

- **API:** na subida, lê a gold, a tabela por cliente e, da silver, contratos e tickets; depois responde da memória.
- **Power BI:** o gerador grava CSVs em `data/powerbi/csv/` com os mesmos dados, e o projeto lê esses arquivos.
- **Groq:** só redige textos, e recebe a ficha do cliente ou do perfil.

## Perfis de clientes

Seis perfis do que cada cliente tem contratado, sobre os 10.378 clientes do universo acima.

- **Variáveis:** número de linhas de receita, tempo de casa e participação de SaaS, licença e manutenção, cloud,
  serviços e software complementar.
- **Uso:** o modelo fica na gold e classifica clientes novos ou contratações simuladas sem reajuste.
- **Natureza:** segmentação construída sobre a contratação, não grupos naturais nos dados.

| Perfil | Clientes | MRR |
|---|---|---|
| SaaS de poucas linhas | 37% | 9% |
| Licença e manutenção | 26% | 25% |
| Carteira ampla e antiga | 15% | 25% |
| Recente com várias linhas | 9% | 14% |
| Software com serviços | 9% | 18% |
| Concentrado em serviços | 4% | 9% |

## Resultados

**Os perfis separam os clientes por receita e uso do atendimento, mas não por satisfação.** A comparação usa só o que
não entrou na formação dos grupos; o efeito vai de 0 (nenhuma diferença) a 1.

| O que foi comparado | Entre perfis | Entre grupos formados só pelo porte |
|---|---|---|
| MRR | 0,27 | 0,06 |
| Tickets por contrato | 0,21 | 0,12 |
| Tickets em 12 meses | 0,34 | 0,38 |
| Nota de suporte | menos de 0,01 | menos de 0,01 |
| Nota relacional | menos de 0,01 | menos de 0,01 |

O MRR mediano vai de 77, em *SaaS de poucas linhas*, a 779, em *Concentrado em serviços*. Os testes e a comparação par
a par estão em [`notebooks/05_validacao_estatistica.ipynb`](notebooks/05_validacao_estatistica.ipynb).

## Plataforma web

Carteira com filtros e exportação, ficha do cliente, fluxo de tickets, classificação de uma contratação nova ou
simulada, simulador de LTV e um assistente de perguntas. A API é documentada em `/docs`; o detalhe está em
[`docs/plataforma.md`](docs/plataforma.md).

<table>
<tr>
<td><img src="docs/img/perfis.png" alt="Perfis"><br><sub>Perfis: indicadores e composição</sub></td>
<td><img src="docs/img/carteira.png" alt="Carteira"><br><sub>Carteira e ficha do cliente</sub></td>
</tr>
<tr>
<td><img src="docs/img/tickets.png" alt="Tickets"><br><sub>Fluxo de tickets por etapa</sub></td>
<td><img src="docs/img/classificar.png" alt="Classificar"><br><sub>Classificação de uma contratação simulada</sub></td>
</tr>
<tr>
<td><img src="docs/img/simulador.png" alt="Simulador de LTV"><br><sub>Simulador de LTV</sub></td>
<td><img src="docs/img/assistente.png" alt="Assistente"><br><sub>Assistente de perguntas</sub></td>
</tr>
</table>

- **LTV simulado:** receita recorrente projetada com retenção anual e prazo à escolha, igual para todos os clientes;
  sem margem nem desconto, e sem os clientes sem MRR.
- **Textos gerados:**
  - o código escolhe e ordena os fatos que mais fogem do perfil, com as ações sugeridas;
  - o Groq só redige a manchete e a leitura;
  - a resposta é recusada se citar número fora da ficha, número por extenso ou termo interpretativo;
  - sem a chave, o texto é montado por regras.
- **Assistente:** o modelo escolhe uma entre seis consultas à base, o código a executa, e a resposta traz a tabela e uma
  frase validada contra os resultados.
- **Cache:** textos e respostas do assistente ficam 24 horas em memória, por pergunta normalizada e por consulta.

## Relatório Power BI

Gerado a partir da camada gold em `data/powerbi/JuntaAI.pbip`, em quatro páginas.

<table>
<tr>
<td><img src="docs/img/dashboard-jornada.png" alt="Jornada do Cliente"><br><sub>Jornada do cliente</sub></td>
<td><img src="docs/img/dashboard-perfis.png" alt="Perfis lado a lado"><br><sub>Perfis lado a lado</sub></td>
</tr>
<tr>
<td><img src="docs/img/dashboard-tickets.png" alt="Fluxo de tickets"><br><sub>Fluxo de tickets</sub></td>
<td><img src="docs/img/dashboard-ltv.png" alt="LTV simulado"><br><sub>LTV simulado</sub></td>
</tr>
</table>

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/juntaai/ingestao`, `transformacao` | camadas raw, bronze, silver e gold |
| `src/juntaai/analise`, `modelo` | tabela por cliente, indicadores, LTV, significância e modelo de perfis |
| `src/juntaai/api/` | API, página web, destaques, textos gerados, assistente e cache |
| `src/juntaai/powerbi/` | gerador do relatório |
| `src/juntaai/experimentos/` | seleção do agrupamento |
| `notebooks/` | diagnóstico, exploração, escolha dos grupos, perfis e validação estatística |
| `docs/` | [plataforma](docs/plataforma.md), [seleção dos perfis](docs/experimentos.md) e imagens |
| `tests/` | testes |
| `legacy/` | versão original |
| `Dados/`, `data/` | CSVs de origem e banco DuckDB com resultados gerados (fora do Git) |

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

Depois da gold, a plataforma fica em http://localhost:8765 e o relatório é gerado em `data/powerbi/` (abrir o `.pbip` no
Power BI Desktop e clicar em Atualizar):

```powershell
.venv\Scripts\python -m juntaai.api.app
.venv\Scripts\python -m juntaai.powerbi.gerar
```

A seleção do agrupamento (cerca de 10 minutos, resultados em `data/experimentos/`) é necessária antes do notebook 03:

```powershell
.venv\Scripts\python -m juntaai.experimentos.carteira
.venv\Scripts\python -m juntaai.experimentos.checagens
```

### Configuração

| Variável | Uso |
|---|---|
| `GROQ_API_KEY` | chave da API do [Groq](https://console.groq.com); os dados da ficha são enviados ao serviço. Sem ela, os textos são montados por regras e o assistente fica indisponível |
| `JUNTAAI_MODELO` | modelos do Groq em ordem de preferência, separados por vírgula; padrão `openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b`. Quando a cota diária de um acaba, o pedido segue para o próximo |
| `JUNTAAI_CACHE_HORAS` | validade do cache de textos, em horas; padrão 24 |
