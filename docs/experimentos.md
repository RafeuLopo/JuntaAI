# Experimentos de agrupamento

Como se chegou aos seis perfis de `gold.perfil_contratacao`.

## Como as soluções foram avaliadas

Os critérios de cada experimento foram fixados antes da execução. Em comum:

- **Estabilidade:** o agrupamento é refeito em subamostras de 80% e com outras sementes, e precisa se repetir.
- **Equilíbrio:** nenhum grupo com menos de 3% ou mais de 50% dos clientes.
- **Interpretação:** uma árvore de decisão rasa precisa reproduzir os grupos.
- **Referência sem grupos:** o mesmo algoritmo é aplicado a dados sorteados com distribuições e correlações
  parecidas, sem grupos. O que aparece neles não pode ser atribuído à existência de perfis.

## O que foi testado

| Experimento | Dados que formam os grupos | Algoritmos | Resultado |
|---|---|---|---|
| Atendimento e satisfação | MRR, linhas, tickets, notas e indicadores de dado ausente | K-Means, mistura gaussiana, hierárquico, HDBSCAN, PAM, k-prototypes, classes latentes, consenso | Aprovado nos critérios, mas o padrão de dados ausentes reproduz os grupos (acurácia balanceada de 0,92) |
| Tickets | Clientes com MRR e ticket: carteira, valor e perfil dos tickets | K-Means, mistura gaussiana | Aprovado, mas a referência sem grupos iguala ou supera a estabilidade de 5 dos 6 finalistas, e parte das soluções só separa quem tem cada tipo de ticket |
| Carteira | Só contratos: linhas, tempo de casa e composição | K-Means, mistura gaussiana | 11 de 24 configurações aprovadas; os perfis vêm daqui |

## Por que os seis perfis

A solução é um K-Means de 6 grupos sobre número de linhas de receita, tempo de casa e participação de SaaS, licença e
manutenção, cloud, serviços e software complementar.

- **Só dados de contrato**, completos para todos os clientes: nenhum grupo nasce de dado faltando. Tickets e notas
  descrevem os perfis depois de formados.
- **Estável:** ARI de 0,97 entre subamostras e Jaccard mínimo de 0,93 por grupo.
- **Interpretável:** cada perfil cabe em uma frase, e três deles podem ser aplicados por um filtro de duas condições.
- **Não repete o porte** do cliente.

## Os perfis diferem no que não os formou?

Comparação por Kruskal-Wallis ou qui-quadrado e, nas variáveis numéricas, Mann-Whitney em cada par de perfis com
correção de Bonferroni. Como o número de clientes é grande, vale o tamanho do efeito, não o valor-p.

- MRR, valor e quantidade de contratos, produtos e tickets diferem, com efeito de médio a alto.
- As notas de suporte e relacional praticamente não diferem: nenhum par de perfis tem diferença relevante.

## O que os perfis não são

- **Não são grupos naturais.** São uma segmentação construída: os clientes variam de forma contínua, e a silhouette
  fica pouco acima da obtida em dados sem grupos (0,43 contra no máximo 0,40).
- **Nem todos são igualmente firmes.** *SaaS de poucas linhas* e *licença e manutenção* reaparecem em outras
  configurações; os demais dependem mais das escolhas de modelagem.
- **Não medem risco de cancelamento.** Os dados não têm data de cancelamento.

## Onde ver

- Escolha dos grupos: [`notebooks/03_escolha_dos_grupos.ipynb`](../notebooks/03_escolha_dos_grupos.ipynb).
- Perfis: [`notebooks/04_perfil_de_clientes.ipynb`](../notebooks/04_perfil_de_clientes.ipynb).
- Comparação estatística: [`notebooks/05_validacao_estatistica.ipynb`](../notebooks/05_validacao_estatistica.ipynb).
- Código dos dois primeiros experimentos: histórico do Git, commit `7523ae3`.
