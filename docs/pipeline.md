# Pipeline de dados

Detalhe de cada camada de `data/juntaai.duckdb`. O quadro das camadas e o fluxo geral estão no
[README](../README.md).

## raw e bronze

- **raw:** cópia fiel dos CSVs. Converte de Windows-1252 para UTF-8 quando preciso, grava todas as colunas como texto
  e acrescenta `_arquivo` e `_carregado_em`.
- **bronze:** views sem cópia de dados. As partes de uma mesma fonte (`telemetria_1` a `_11`) são unidas com
  `UNION ALL BY NAME`.

## silver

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

## Tabela por cliente

`analise/clientes.py`. Calculada da silver a cada execução, sem ser gravada.

- **Universo:** 10.378 clientes com contrato vigente e ao menos um contrato não gratuito de valor positivo, fora do
  segmento `TOTVS`.
- **Janelas de tempo:** terminam na data de corte, 26/03/2025.
- **Ausência de dado:** contagens são zero quando o cliente não aparece na fonte; médias, proporções e recências são
  nulas quando não há o que medir.
- **Tickets:** os `deleted` são ignorados e cada `ticket_id` conta uma vez. As filas `CST - ...` são atendimento
  administrativo; as demais, de produto.

## gold

`modelo/perfis.py`: K-Means de 6 grupos.

- **Variáveis:** número de linhas de receita, tempo de casa e participação de cada tipo de contrato nos contratos
  vigentes.
- **Preparo:** `log1p` nas variáveis assimétricas, corte no percentil 99 e escala por mediana e intervalo interquartil.
- **Classificação sem reajuste:** a escala e os centros ficam na gold, então clientes novos e contratações simuladas
  são medidos na mesma escala.
- **Nomes dos perfis:** vêm das médias de cada grupo, não da numeração do algoritmo.

## Consumo

- **API:** na subida, lê a gold, a tabela por cliente e, da silver, contratos e tickets; depois responde da memória.
- **Power BI:** o gerador grava CSVs em `data/powerbi/csv/` com os mesmos dados, e o projeto lê esses arquivos.
- **Groq:** só redige textos, e recebe a ficha do cliente ou do perfil.
