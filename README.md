# Análise multimodal com Vision-Language Models em food delivery

Projeto de pesquisa de **Pedro Henrique Rocha de Jesus** na disciplina MAC0215 (Atividade Curricular em Pesquisa),
IME-USP, 2º semestre de 2026.

**Pergunta:** os Vision-Language Models (VLMs) são viáveis para analisar imagens de comida em situações típicas de food
delivery?

Avaliamos dois VLMs abertos, **Qwen3-VL-8B-Instruct** e **Qwen3-VL-4B-Instruct**, **sem nenhum treino** (zero-shot),
em quatro frentes, sempre com **datasets públicos**, amostras de 100 a 200 imagens, intervalos de confiança de
Wilson, comparação pareada entre os modelos (teste de McNemar) e, quando faz sentido, um baseline clássico treinado.

| Eixo | Pergunta | Notebook |
|---|---|---|
| Base: reconhecimento | O VLM identifica o prato entre 101 classes? | [`02_vlm_food_recognition`](notebooks/02_vlm_food_recognition.ipynb) |
| Itens faltantes | O VLM percebe que um item do prato sumiu? | [`03_missing_items`](notebooks/03_missing_items.ipynb) |
| Imagens geradas por IA | O VLM distingue uma foto real de uma imagem sintética? | [`04_ai_generated_images`](notebooks/04_ai_generated_images.ipynb) |
| Cozimento e qualidade | O VLM reconhece o ponto da carne e uma fruta estragada? | [`05_cooking_and_freshness`](notebooks/05_cooking_and_freshness.ipynb) |

O notebook [`01_datasets_eda`](notebooks/01_datasets_eda.ipynb) explora os seis datasets antes de qualquer modelo, e o
[`06_benchmark`](notebooks/06_benchmark.ipynb) consolida tudo numa tabela única.

## Resultados

![Acurácia dos dois VLMs por tarefa, com intervalos de Wilson, o acaso e os baselines treinados](figures/06_benchmark_accuracy.png)

| Tarefa | Acaso | Qwen3-VL-8B | Qwen3-VL-4B | Baseline treinado |
|---|---:|---:|---:|---:|
| Reconhecimento · Food-101 (top-1, 101 classes) | 1% | 92,1% | 94,1% | — |
| Item faltante · Brazilian Food Images (blackout / inpainting) | 50% | 88,5% / 87,9% | 89,6% / 90,7% | — |
| Item faltante · FoodSeg103 (blackout / inpainting) | 50% | 79,6% / 82,4% | 79,6% / 82,4% | — |
| Imagem de IA · Food-101 × SDXL | 50% | 87,5% | 94,0% | 89,5% (frequência) |
| Imagem de IA · AiGen-FoodReview (DALL-E 2) | 50% | 52,5% | 58,0% | 86,5% (frequência) |
| Ponto da carne (6 níveis) | 16,7% | 19,6% | 16,7% | 35,3% (cor HSV) |
| Fruta fresca × estragada | 50% | 91,7% | 86,5% | 81,3% (cor HSV) |

Números de [`results/06_benchmark_summary.csv`](results/06_benchmark_summary.csv), com os intervalos de confiança,
a acurácia acima do acaso e os testes de McNemar.

**Resposta curta.** Sem treino, os VLMs são viáveis quando a resposta está **visível e tem nome**: reconhecer o prato,
notar um item que sumiu e reconhecer uma fruta estragada (aqui, acima de um baseline de cor treinado). Eles **não são
viáveis** como detectores de imagens geradas por IA (acertam as do SDXL, mas ficam perto do acaso com as do DALL-E 2,
por um viés forte para "real") nem para **gradações finas** como o ponto da carne (respondem quase sempre *medium
rare*). Uma análise de sensibilidade ao prompt nessas duas tarefas mudou a forma das respostas, mas não o desempenho:
as falhas são do modelo, e não da formulação da pergunta. Entre os dois, o **Qwen3-VL-4B** tem o melhor
custo-benefício: acerta tanto quanto o 8B, ou mais, com metade da memória de GPU.

A discussão completa, com as limitações e os próximos passos, está em [`docs/resultados.md`](docs/resultados.md).

## Como rodar

Os notebooks foram executados no **Google Colab** (pela extensão do Colab no VS Code). O código também tem caminhos
para execução local, mas essa forma **não foi testada**.

| Notebook | Runtime | Tempo aproximado |
|---|---|---|
| 01 · análise exploratória | CPU | ~15 min (downloads) |
| 02 · reconhecimento | GPU A100 ou L4 | ~20 min |
| 03 · itens faltantes | GPU A100 ou L4 | ~45–50 min |
| 04 · imagens geradas por IA | GPU A100 (ou L4, mais lenta na geração) | ~30 min |
| 05 · cozimento e qualidade | GPU A100 ou L4 | ~10–15 min |
| 06 · benchmark | CPU | ~1 min |

- **Ordem:** rode o 01 primeiro (ele prepara o cache dos dados no Drive); os notebooks 02 a 05 são independentes entre
  si; o 06 precisa dos resultados de todos eles. O modelo de 8B ocupa cerca de 17,5 GB e **não cabe numa GPU T4**.
- **Google Drive:** no Colab, cada notebook usa a pasta `MyDrive/vlm-food-multimodal-analysis/`, com `data/` (um zip
  por dataset), `cache/` (progresso parcial: se a sessão cair, o notebook retoma de onde parou), `results/` e
  `figures/`. Depois de rodar, copie `results/` e `figures/` para o repositório.
- **Chave do Roboflow:** o dataset steak_doneness exige uma chave **privada** de API gratuita, pedida na hora com
  `getpass` (não é exibida nem salva). Depois do primeiro download, o notebook usa o zip do Drive.
- **Mendeley Data:** se o download do Brazilian Food Images falhar (o servidor às vezes recusa conexões do Colab),
  baixe-o manualmente e coloque o zip em `data/brazilian_food.zip` no Drive (instruções no notebook 03).
- **Dependências:** [`requirements.txt`](requirements.txt). Cada notebook imprime, na Sessão 0, as versões que usou.
- **Reprodutibilidade:** amostras sorteadas com semente fixa (42 no notebook 01; 100 nos demais), decodificação
  gulosa nos VLMs (equivale à temperatura 0) e saída em JSON validada.

## Estrutura

```
├── docs/
│   ├── cronograma.md   # as 111 h do projeto, com o artefato de cada tarefa
│   ├── literatura.md   # fundamentos de VLMs, fichamentos e síntese
│   ├── datasets.md     # fonte, licença, citação e tamanho de cada dataset e modelo
│   └── resultados.md   # resultados e discussão de viabilidade
├── notebooks/          # 01 a 06
├── results/            # tabelas (CSV) geradas pelos notebooks
├── figures/            # figuras (PNG) geradas pelos notebooks
└── requirements.txt
```

Nenhum dataset é versionado: os notebooks baixam os dados. Fontes, licenças e citações em
[`docs/datasets.md`](docs/datasets.md); referências bibliográficas em [`docs/literatura.md`](docs/literatura.md).

## Licença

O código deste repositório está sob a licença [MIT](LICENSE). Os datasets e os modelos usados seguem as licenças
próprias, listadas em [`docs/datasets.md`](docs/datasets.md).
