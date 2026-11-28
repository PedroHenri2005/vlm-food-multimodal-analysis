# Cronograma de atividades

Projeto MAC0215 — Análise multimodal com Vision-Language Models (VLMs) em food delivery
2º semestre de 2026

**Total: 111 horas** = 20 h (agosto) + 40 h (setembro) + 26 h (outubro) + 25 h (novembro).
Reuniões e redação do relatório não estão incluídas, conforme as regras da disciplina.

Cada tarefa traz as horas, uma descrição breve de como foi feita e o artefato do repositório que a cumpre.

## Agosto — 20 h
Revisão bibliográfica e fundamentos de aprendizado multimodal.

| Tarefa | Horas | Como foi feita | Artefato |
|---|---:|---|---|
| Leitura e fichamento: YOLO, detecção de objetos em tempo real (Redmon et al., 2016) | 3 | Leitura do artigo completo (versão arXiv) e fichamento: problema, método, dados, métricas, resultados da Tabela 1, limitações e relação com o projeto | [`docs/literatura.md`](literatura.md), seção 2.1 |
| Leitura e fichamento: reconhecimento de comida com MobileNetV2 pré-treinada (Rokhva et al., 2024) | 3 | Leitura do texto completo (versão arXiv), fichamento no mesmo formato e conferência da referência da versão em revista | [`docs/literatura.md`](literatura.md), seção 2.2 |
| Leitura e fichamento: dados sintéticos com modelos de difusão para classificação de comida (Koh et al., 2025) | 3 | Leitura do texto completo e fichamento, com os resultados da Tabela 1 (classes da cabeça e da cauda) | [`docs/literatura.md`](literatura.md), seção 2.3 |
| Leitura e fichamento: VLMs para avaliação alimentar (Romero-Tapiador et al., 2025) | 4 | Leitura do texto completo e fichamento do dataset, da métrica EWR e dos resultados dos seis VLMs; o que não foi possível confirmar ficou marcado como "a verificar" | [`docs/literatura.md`](literatura.md), seção 2.4 |
| Leitura e fichamento: framework híbrido visão-linguagem com confiança (Göz et al., 2026) | 3 | Leitura pelo PubMed Central (resumo e seção de dados) e fichamento; os detalhes não confirmados ficaram marcados como "a verificar" | [`docs/literatura.md`](literatura.md), seção 2.5 |
| Estudo dos fundamentos de VLMs: codificador visual, projeção, LLM, prompting e saída estruturada | 2 | Estudo do CLIP e do LLaVA e da arquitetura codificador visual + projeção + LLM; texto com um diagrama e as práticas de prompt zero-shot, saída em JSON e decodificação gulosa | [`docs/literatura.md`](literatura.md), seção 1 |
| Síntese comparativa da literatura (tarefas, modelos, datasets e métricas) | 2 | Tabela comparativa dos cinco trabalhos e levantamento das lacunas que motivam o projeto | [`docs/literatura.md`](literatura.md), seção 3 |
| **Subtotal** | **20** | | |

## Setembro — 40 h
Datasets públicos, primeiras implementações e os três eixos de estudo.

| Tarefa | Horas | Como foi feita | Artefato |
|---|---:|---|---|
| Levantamento e seleção de datasets públicos de comida (licença, tamanho, formato e acesso) | 3 | Busca de datasets públicos para cada eixo e conferência de licença, tamanho, formato e forma de acesso; o FoodFake-30K foi descartado por exigir assinatura | [`docs/datasets.md`](datasets.md) |
| Preparação do ambiente: requirements, execução local e no Colab, download reprodutível dos dados | 2 | Lista de dependências, detecção do ambiente (Colab ou local), cache dos dados em um zip por dataset no Google Drive, downloads com novas tentativas e progresso gravado em arquivo | [`requirements.txt`](../requirements.txt); Sessão 0 e "Como rodar" de cada notebook |
| Análise exploratória com NumPy e OpenCV: classes, resoluções e histogramas de cor | 5 | Notebook com o inventário dos seis datasets, a distribuição de classes, a resolução, o formato e os metadados EXIF, os histogramas HSV e a área ocupada pelos itens anotados | [`notebooks/01_datasets_eda.ipynb`](../notebooks/01_datasets_eda.ipynb) |
| Pipeline base de VLM: carregamento do modelo, prompt e saída em JSON validada | 4 | Funções para carregar o VLM, chamar o modelo com decodificação gulosa, extrair e validar o JSON da resposta e gravar o progresso, todas com testes | [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb) |
| Reconhecimento de comida zero-shot com VLM numa amostra do Food-101 | 4 | Uma imagem por classe da validação do Food-101 (101 imagens), prompt com a lista das 101 classes (top-3), executado com os modelos de 8B e de 4B | [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb) |
| Itens faltantes: segmentação com SAM e comparação com as máscaras de referência (mIoU) | 5 | SAM ViT-H com a caixa da máscara de referência nos 915 pares do Brazilian Food Images e em 100 itens do FoodSeg103; IoU, mIoU por classe e filtro de cobertura | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Itens faltantes: omissão sintética de itens (pixel zeroing e inpainting) | 4 | Remoção do item pela máscara dilatada: região zerada ou preenchida pelo Stable Diffusion Inpainting, com só a região colada de volta na foto original | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Itens faltantes: primeira verificação cruzada imagem × pedido com VLM | 2 | Prompt no formato de um pedido com três itens esperados, aplicado à foto original e à editada em 5 pares de 5 classes diferentes (análise qualitativa) | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb) |
| Imagens geradas por IA: conjunto real × sintético e primeiros testes com VLM | 5 | Geração de 100 imagens com o Stable Diffusion XL, pareadas por prato com 100 fotos do Food-101; seleção do AiGen-FoodReview; normalização de formato, tamanho e metadados; primeiros testes do VLM | [`notebooks/04_ai_generated_images.ipynb`](../notebooks/04_ai_generated_images.ipynb) |
| Cozimento e qualidade: segmentação da região e atributos de cor (HSV) e primeiros testes com VLM | 4 | Recorte das regiões anotadas do steak_doneness, cálculo de atributos de cor (HSV) dentro da região e primeiros testes do VLM no ponto da carne e nas frutas | [`notebooks/05_cooking_and_freshness.ipynb`](../notebooks/05_cooking_and_freshness.ipynb) |
| Documentação dos notebooks do mês | 2 | Texto explicativo no início de cada sessão e após cada resultado importante (o que a sessão faz e como ler o resultado) | Markdown explicativo dos notebooks 01 a 05 |
| **Subtotal** | **40** | | |

## Outubro — 26 h
Métricas quantitativas e qualitativas, e generalização.

| Tarefa | Horas | Como foi feita | Artefato |
|---|---:|---|---|
| Protocolo de avaliação: amostragem estratificada, sementes fixas, métricas (acurácia, precisão, recall, F1, matriz de confusão) e intervalos de confiança de Wilson | 3 | Funções de métricas, do intervalo de Wilson e do teste de McNemar, testadas com valores conhecidos; amostras estratificadas com semente fixa e salvas em arquivo | Sessão de protocolo do [`notebooks/02_vlm_food_recognition.ipynb`](../notebooks/02_vlm_food_recognition.ipynb), repetida nos notebooks 03 a 05 |
| Itens faltantes: avaliação em lote da detecção do item removido (precisão e recall) | 4 | Cada par incluído avaliado em três condições (original, blackout e inpainting), em chamadas independentes, com os dois modelos; recall, precisão, pares totalmente corretos e McNemar | [`notebooks/03_missing_items.ipynb`](../notebooks/03_missing_items.ipynb); [`results/`](../results/) |
| Imagens geradas por IA: avaliação do VLM e de um baseline clássico (metadados EXIF e artefatos de frequência) | 5 | Regras de metadados antes e depois da normalização; espectro radial de Fourier com regressão logística (validação cruzada em 5 partes); VLM nas 400 imagens normalizadas | [`notebooks/04_ai_generated_images.ipynb`](../notebooks/04_ai_generated_images.ipynb); [`results/`](../results/) |
| Cozimento e qualidade: avaliação do VLM contra o baseline de cor | 4 | Baseline de cor treinado em imagens fora da avaliação; VLM em 102 recortes do steak (métricas ordinais: exata, ±1 e erro médio) e em 96 imagens de frutas | [`notebooks/05_cooking_and_freshness.ipynb`](../notebooks/05_cooking_and_freshness.ipynb); [`results/`](../results/) |
| Generalização: repetição das avaliações num segundo dataset de cada eixo | 6 | O mesmo protocolo aplicado ao FoodSeg103 (itens faltantes), ao AiGen-FoodReview (imagens de IA) e às frutas frescas × estragadas (qualidade), incluindo o teste do baseline de frequência entre geradores | Notebooks 03 (FoodSeg103), 04 (AiGen-FoodReview) e 05 (frutas frescas × estragadas) |
| Análise qualitativa dos erros: galerias de acertos e falhas de cada eixo | 4 | Grades de acertos e erros do modelo principal em cada eixo, revisadas manualmente (nenhuma imagem com pessoas) e comentadas no texto dos notebooks | Galerias nos notebooks 03 a 05; [`figures/`](../figures/) |
| **Subtotal** | **26** | | |

## Novembro — 25 h
Benchmark final, visualização e conclusões.

| Tarefa | Horas | Como foi feita | Artefato |
|---|---:|---|---|
| Benchmark entre VLMs (Qwen3-VL 4B e 8B) nos três eixos. **O benchmark é executado nos notebooks 02 a 05**, que rodam os dois modelos nas mesmas amostras, **e consolidado no notebook 06** | 6 | Os dois modelos rodaram nas mesmas imagens de cada eixo, e o notebook 06 reuniu as previsões numa comparação pareada (McNemar) por tarefa | Notebooks 02 a 05; [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb) |
| Medição de custo: tempo por imagem e memória de GPU | 2 | Tempo de cada chamada (sem a de aquecimento) e pico de memória de GPU medidos nos notebooks 02 a 05 e analisados por GPU no notebook 06 | Notebooks 02 a 05 (medição); [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb) (análise) |
| Consolidação dos resultados numa tabela única | 3 | As acurácias foram recalculadas a partir das previsões salvas e conferidas com as tabelas dos notebooks de origem, e reunidas com o acaso, os baselines e os intervalos de Wilson | [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb); [`results/`](../results/) |
| Visualizações com pandas, seaborn e matplotlib | 5 | Gráficos de cada notebook e as figuras finais: acurácia por tarefa com intervalos, mapa de calor da acurácia acima do acaso e custo por GPU | [`notebooks/06_benchmark.ipynb`](../notebooks/06_benchmark.ipynb); [`figures/`](../figures/) |
| Discussão: viabilidade dos VLMs, limitações e próximos passos | 3 | Texto que interpreta os resultados por eixo, compara com os baselines e com a literatura e responde à pergunta de viabilidade, com uma análise de sensibilidade ao prompt nas duas tarefas em que os VLMs falharam (notebooks 04 a 06) | [`docs/resultados.md`](resultados.md) |
| Organização final do repositório: README, reprodutibilidade, licenças e citações | 4 | README com resultados e instruções de execução, licença do código, fontes e licenças dos datasets e dos modelos, versões das dependências | [`README.md`](../README.md); [`docs/datasets.md`](datasets.md) |
| Revisão final do código e da documentação | 2 | Conferência dos links, dos números citados contra os arquivos de resultados (com correção de arredondamentos) e das saídas dos notebooks | Notebooks e `docs/` |
| **Subtotal** | **25** | | |
