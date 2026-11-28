# Cronograma de atividades

Projeto MAC0215 — Análise multimodal com Vision-Language Models (VLMs) em food delivery
2º semestre de 2026

**Total: 111 horas** = 20 h (agosto) + 40 h (setembro) + 26 h (outubro) + 25 h (novembro).
Reuniões e redação do relatório não estão incluídas, conforme as regras da disciplina.

Cada tarefa aponta para o artefato do repositório que a cumpre.

## Agosto — 20 h
Revisão bibliográfica e fundamentos de aprendizado multimodal.

| Tarefa | Horas | Artefato |
|---|---:|---|
| Leitura e fichamento: YOLO, detecção de objetos em tempo real (Redmon et al., 2016) | 3 | [`docs/literatura.md`](literatura.md), seção 2.1 |
| Leitura e fichamento: reconhecimento de comida com MobileNetV2 pré-treinada (Rokhva et al., 2024) | 3 | [`docs/literatura.md`](literatura.md), seção 2.2 |
| Leitura e fichamento: dados sintéticos com modelos de difusão para classificação de comida (Koh et al., 2025) | 3 | [`docs/literatura.md`](literatura.md), seção 2.3 |
| Leitura e fichamento: VLMs para avaliação alimentar (Romero-Tapiador et al., 2025) | 4 | [`docs/literatura.md`](literatura.md), seção 2.4 |
| Leitura e fichamento: framework híbrido visão-linguagem com confiança (Göz et al., 2026) | 3 | [`docs/literatura.md`](literatura.md), seção 2.5 |
| Estudo dos fundamentos de VLMs: codificador visual, projeção, LLM, prompting e saída estruturada | 2 | [`docs/literatura.md`](literatura.md), seção 1 |
| Síntese comparativa da literatura (tarefas, modelos, datasets e métricas) | 2 | [`docs/literatura.md`](literatura.md), seção 3 |
| **Subtotal** | **20** | |

## Setembro — 40 h
Datasets públicos, primeiras implementações e os três eixos de estudo.

| Tarefa | Horas | Artefato |
|---|---:|---|
| Levantamento e seleção de datasets públicos de comida (licença, tamanho, formato e acesso) | 3 | [`docs/datasets.md`](datasets.md) |
| Preparação do ambiente: requirements, execução local e no Colab, download reprodutível dos dados | 2 | [`requirements.txt`](../requirements.txt); Sessão 0 e "Como rodar" de cada notebook |
| Análise exploratória com NumPy e OpenCV: classes, resoluções e histogramas de cor | 5 | [`notebooks/01_datasets_eda.ipynb`](../notebooks/01_datasets_eda.ipynb) |
| Pipeline base de VLM: carregamento do modelo, prompt e saída em JSON validada | 4 | [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb) |
| Reconhecimento de comida zero-shot com VLM numa amostra do Food-101 | 4 | [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb) |
| Itens faltantes: segmentação com SAM e comparação com as máscaras de referência (mIoU) | 5 | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Itens faltantes: omissão sintética de itens (pixel zeroing e inpainting) | 4 | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Itens faltantes: primeira verificação cruzada imagem × pedido com VLM | 2 | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Imagens geradas por IA: conjunto real × sintético e primeiros testes com VLM | 5 | [`notebooks/04_ai_generated_images.ipynb`](../notebooks/04_ai_generated_images.ipynb) |
| Cozimento e qualidade: segmentação da região e atributos de cor (HSV) e primeiros testes com VLM | 4 | [`notebooks/05_cooking_and_freshness.ipynb`](../notebooks/05_cooking_and_freshness.ipynb) |
| Documentação dos notebooks do mês | 2 | Markdown explicativo dos notebooks 01 a 05 |
| **Subtotal** | **40** | |

## Outubro — 26 h
Métricas quantitativas e qualitativas, e generalização.

| Tarefa | Horas | Artefato |
|---|---:|---|
| Protocolo de avaliação: amostragem estratificada, sementes fixas, métricas (acurácia, precisão, recall, F1, matriz de confusão) e intervalos de confiança de Wilson | 3 | Sessão de protocolo do [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb), repetida nos notebooks 03 a 05 |
| Itens faltantes: avaliação em lote da detecção do item removido (precisão e recall) | 4 | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb); [`results/`](../results/) |
| Imagens geradas por IA: avaliação do VLM e de um baseline clássico (metadados EXIF e artefatos de frequência) | 5 | [`notebooks/04_ai_generated_images.ipynb`](../notebooks/04_ai_generated_images.ipynb); [`results/`](../results/) |
| Cozimento e qualidade: avaliação do VLM contra o baseline de cor | 4 | [`notebooks/05_cooking_and_freshness.ipynb`](../notebooks/05_cooking_and_freshness.ipynb); [`results/`](../results/) |
| Generalização: repetição das avaliações num segundo dataset de cada eixo | 6 | Notebooks 03 (FoodSeg103), 04 (AiGen-FoodReview) e 05 (frutas frescas × estragadas) |
| Análise qualitativa dos erros: galerias de acertos e falhas de cada eixo | 4 | Galerias nos notebooks 03 a 05; [`figures/`](../figures/) |
| **Subtotal** | **26** | |

## Novembro — 25 h
Benchmark final, visualização e conclusões.

| Tarefa | Horas | Artefato |
|---|---:|---|
| Benchmark entre VLMs (Qwen3-VL 4B e 8B) nos três eixos. **O benchmark é executado nos notebooks 02 a 05**, que rodam os dois modelos nas mesmas amostras, **e consolidado no notebook 06** | 6 | Notebooks 02 a 05; [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb) |
| Medição de custo: tempo por imagem e memória de GPU | 2 | Notebooks 02 a 05 (medição); [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb) (análise) |
| Consolidação dos resultados numa tabela única | 3 | [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb); [`results/`](../results/) |
| Visualizações com pandas, seaborn e matplotlib | 5 | [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb); [`figures/`](../figures/) |
| Discussão: viabilidade dos VLMs, limitações e próximos passos | 3 | [`docs/resultados.md`](resultados.md) |
| Organização final do repositório: README, reprodutibilidade, licenças e citações | 4 | [`README.md`](../README.md); [`docs/datasets.md`](datasets.md) |
| Revisão final do código e da documentação | 2 | Notebooks e `docs/` |
| **Subtotal** | **25** | |
