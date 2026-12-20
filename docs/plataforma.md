# Plataforma

API em FastAPI e página única (`src/juntaai/api/web/index.html`), servidas por `python -m juntaai.api.app` na porta
8765. Os dados são lidos do banco uma vez, na subida, e ficam em memória.

## Telas

| Tela | Conteúdo |
|---|---|
| Perfis | indicadores, composição, segmento e UF de cada perfil, com a leitura do perfil |
| Carteira | lista filtrável (perfil, UF, segmento, MRR mínimo, código) com exportação em CSV e ficha do cliente |
| Tickets | tickets dos últimos 12 meses por etapa do atendimento, com filtros de perfil, tipo e prioridade |
| Classificar | perfil indicado para uma contratação nova ou para a contratação de um cliente alterada |
| Simulador de LTV | receita projetada por perfil, com retenção e prazo à escolha |
| Assistente | botão no canto da página que abre um chat |

## API

| Rota | Função |
|---|---|
| `GET /api/opcoes` | perfis com indicadores e leitura por regra, filtros disponíveis |
| `GET /api/clientes`, `/api/clientes.csv` | lista filtrada, paginada, e exportação completa |
| `GET /api/clientes/{codigo}` | ficha do cliente |
| `GET /api/clientes/{codigo}/resumo` | manchete, leitura e ações sugeridas do cliente |
| `GET /api/perfis/{nome}/resumo` | manchete, leitura e ações sugeridas do perfil |
| `GET /api/tickets` | tickets por etapa, com a lista de uma etapa |
| `GET /api/ltv?retencao=&meses=` | receita projetada por perfil e da base toda |
| `POST /api/classificar` | perfil de uma lista de contratos e anos de casa |
| `POST /api/assistente` | resposta a uma pergunta, com tabela e fatos |

## LTV simulado

`juntaai.analise.ltv`. A receita esperada é o MRR vezes a soma, mês a mês, da probabilidade de o cliente continuar,
com retenção anual constante: `sum(retencao ** (m / 12) for m in 1..meses)`. Os dados não têm data de cancelamento,
então a retenção é uma premissa, igual para todos. O valor é receita, sem margem nem taxa de desconto.

## Textos gerados

1. `destaques.py` compara o cliente com o perfil dele (ou o perfil com a base toda) e produz os fatos que mais se
   afastam do esperado, ordenados por peso, cada um com a ação sugerida quando há. As regras cobrem MRR contra a mediana,
   linhas que o perfil tem e o cliente não, volume e tipo de ticket, tendência dos últimos dois semestres, contratos
   suspensos ou pendentes, contratações e propostas recentes, tempo de casa e linhas de receita.
2. `ia.py` monta uma ficha com os dados básicos e os destaques e pede ao modelo, em JSON, uma manchete e uma leitura de 2
   ou 3 frases. As ações vêm direto dos destaques.
3. A resposta é recusada, e o modelo chamado de novo com o motivo (até 3 tentativas), se citar número fora da ficha, número
   por extenso, símbolo de moeda, termo interpretativo ou assunto que a análise não cobre.
4. Se o serviço falhar ou as tentativas acabarem, a tela mostra o texto montado por regras (`resumo.py`).

A verificação não detecta conclusões erradas que não usem números nem esses termos.

## Assistente

`assistente.py`. O modelo não vê os dados. Em dois passos, ele escolhe a consulta e preenche os parâmetros; depois recebe
o resultado calculado pelo código e escreve uma ou duas frases, com a mesma verificação dos textos acima.

| Consulta | Parâmetros |
|---|---|
| `perfil` | perfil |
| `comparar_perfis` | métrica, perfis (opcional) |
| `lista_clientes` | perfil, UF, segmento, MRR mínimo, ordem, limite (opcionais) |
| `cliente` | código |
| `tickets` | perfil, tipo, prioridade (opcionais) |
| `ltv` | perfil, retenção, meses (opcionais) |

Perfil, UF, segmento, tipo e prioridade são resolvidos contra os valores existentes, sem diferenciar caixa nem acentos. Pergunta
que nenhuma consulta cobre recebe a lista do que o assistente faz.

## Cache e limites

`cache.py` guarda em memória, por `JUNTAAI_CACHE_HORAS`, os textos aprovados e as respostas do assistente, por pergunta
normalizada e por consulta resolvida. Resultados por regra e falhas não são guardados. Cada modelo do Groq tem cota diária
própria (100 pedidos por modelo na conta usada nos testes) e limite por minuto; `JUNTAAI_MODELO` aceita uma lista, e um modelo
sem cota é pulado até o fim da espera informada pelo serviço.
