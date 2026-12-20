# Junta.AI

Segmentação de clientes por contratação, plataforma web e relatório Power BI, sobre a base fornecida pela TOTVS ao
Enterprise Challenge 2025 da FIAP. A versão original está em [`legacy/`](legacy/), apenas para consulta.

```
CSVs → DuckDB (raw → bronze → silver → gold) → perfis (K-Means) → plataforma web + API (FastAPI) e Power BI
```

## Pipeline de dados

Tudo roda em um único banco DuckDB (`data/juntaai.duckdb`), com um schema por camada. Cada etapa lê só a anterior e pode
ser reexecutada.

| Camada | Código | O que faz | Resultado |
|---|---|---|---|
| raw | `ingestao/raw.py` | Copia cada CSV de `Dados/` para uma tabela, com o mesmo nome. Converte de Windows-1252 para UTF-8 quando preciso, grava todas as colunas como texto e acrescenta `_arquivo` e `_carregado_em` | 25 tabelas; a telemetria vem em 11 partes |
| bronze | `ingestao/bronze.py` | Uma view por fonte, sem copiar dados. As partes de uma mesma fonte (`telemetria_1` a `_11`) são reunidas com `UNION ALL BY NAME` | 13 views |
| silver | `transformacao/silver.py` | Uma tabela limpa e tipada por fonte | 13 tabelas |
| gold | `transformacao/gold.py` | Monta a tabela por cliente, ajusta o modelo de perfis e grava o resultado | `perfil_contratacao`, `modelo_escala`, `modelo_centros` |

**Silver.** Nomes em `snake_case`; código do cliente sempre em `cliente_id`, em maiúsculas e sem o sufixo de loja `00`;
texto vazio, `NULL` e `None` viram nulo. As conversões de tipo são estritas: um valor fora do formato interrompe a
carga.
Valores suspeitos são mantidos e marcados em colunas próprias (por exemplo `valor_invalido`); linhas idênticas são
removidas, exceto na telemetria, que não tem identificador nem horário para distinguir repetição de erro. Não há
agregação nem filtro de clientes. Tabelas: `contratos` (`vigente` marca ATIVO, FATURAR, SUSPENSO e PENDENTE),
`contratacoes`, `clientes_desde`, `mrr`, `propostas`, `tickets`, `telemetria` e seis `nps_*` (aquisição, implantação,
onboarding, produto, suporte e relacional).

**Tabela por cliente** (`analise/clientes.py`). Calculada da silver a cada execução, sem ser gravada. O universo são os
10.378 clientes com contrato vigente e ao menos um contrato não gratuito de valor positivo, fora do segmento `TOTVS`.
Janelas de tempo terminam na data de corte, 26/03/2025. Contagens são zero quando o cliente não aparece na fonte;
médias, proporções e recências são nulas quando não há o que medir. Tickets `deleted` são ignorados e cada `ticket_id`
conta uma vez; as filas `CST - ...` são atendimento administrativo, as demais, de produto.

**Gold.** O modelo (`modelo/perfis.py`) é um K-Means de 6 grupos sobre número de linhas de receita, tempo de casa e
participação de cada tipo de contrato nos contratos vigentes. As variáveis assimétricas passam por `log1p`, são cortadas
no percentil 99 e escaladas por mediana e intervalo interquartil. A escala e os centros ficam na gold, e por isso
clientes novos e contratações simuladas são classificados sem reajustar o modelo. Os nomes dos perfis vêm das médias de
cada grupo, não da numeração do algoritmo.

**Consumo.** Na subida, a API lê a gold, a tabela por cliente e, da silver, contratos e tickets, e passa a responder a
partir da memória. O gerador do Power BI grava CSVs em `data/powerbi/csv/` com os mesmos dados e o projeto lê esses
arquivos. O Groq só é chamado para redigir textos e recebe a ficha do cliente ou do perfil.

## Perfis de clientes

Seis perfis do que cada cliente tem contratado (número de linhas de receita, tempo de casa e participação de SaaS,
licença e manutenção, cloud, serviços e software complementar), sobre os 10.378 clientes com contrato vigente e ao menos
um contrato não gratuito de valor positivo, fora do segmento `TOTVS`, com data de corte em 26/03/2025. O modelo ajustado
fica na camada gold e classifica clientes novos ou contratações simuladas sem reajuste.

| Perfil | Clientes | MRR |
|---|---|---|
| SaaS de poucas linhas | 37% | 9% |
| Licença e manutenção | 26% | 25% |
| Carteira ampla e antiga | 15% | 25% |
| Recente com várias linhas | 9% | 14% |
| Software com serviços | 9% | 18% |
| Concentrado em serviços | 4% | 9% |

É uma segmentação construída sobre a contratação, não grupos naturais nos dados.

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

- **LTV simulado:** receita recorrente projetada com retenção anual e prazo à escolha, igual para todos os clientes, sem
  margem nem desconto. Clientes sem MRR ficam fora.
- **Textos gerados:** o código seleciona e ordena os fatos que mais fogem do perfil e as ações sugeridas; o modelo de
  linguagem (Groq) só redige a manchete e a leitura. A resposta é recusada se citar número que não está na ficha, número
  por extenso ou termo interpretativo. Sem a chave, o texto é montado por regras.
- **Assistente:** o modelo escolhe uma entre seis consultas à base e o código a executa; a resposta traz a tabela e uma
  frase validada contra os resultados.
- **Cache:** textos e respostas do assistente ficam em memória por 24 horas, por pergunta normalizada e por consulta.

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
