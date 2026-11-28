# Revisão bibliográfica

Este documento reúne os fundamentos de Vision-Language Models (VLMs), os fichamentos dos cinco artigos estudados
e uma síntese comparativa.

**Como ler os fichamentos.** Todo número citado indica a seção ou a tabela do artigo de onde saiu. O que não pôde
ser confirmado no texto do artigo está marcado como **(a verificar)**.

---

## 1. Fundamentos de VLMs

Um **Vision-Language Model** recebe uma imagem e um texto e produz texto. Ele permite fazer uma pergunta em
linguagem natural sobre uma foto ("este prato tem arroz?") sem treinar um modelo para cada tarefa.

### 1.1 Duas linhas que levaram aos VLMs atuais

- **Alinhamento imagem-texto (CLIP).** Radford et al. (2021) treinam um codificador de imagem e um codificador de
  texto para que a imagem e a sua legenda fiquem próximas num mesmo espaço vetorial (aprendizado contrastivo). Com
  isso, classificar vira comparar: a imagem é atribuída ao texto ("uma foto de pizza", "uma foto de sushi") mais
  parecido com ela, sem treino específico. Essa é a ideia de **classificação zero-shot**.
- **Instrução visual (LLaVA).** Liu et al. (2023) ligam um codificador visual do tipo CLIP a um modelo de linguagem
  grande (LLM) por uma **camada de projeção**, que traduz as características da imagem para o espaço de tokens do
  LLM. O conjunto é ajustado com dados de instrução (pergunta sobre a imagem → resposta), e o modelo passa a
  conversar sobre imagens.

### 1.2 Arquitetura típica

```
 imagem ──► codificador visual (ViT) ──► projeção ──► tokens visuais ─┐
                                                                       ├──► LLM ──► texto (resposta)
 texto (prompt) ──────────────────────────────────► tokens de texto ──┘
```

1. **Codificador visual:** em geral um Vision Transformer (ViT), que divide a imagem em pedaços (*patches*) e gera
   um vetor por pedaço.
2. **Projeção:** uma camada (linear ou um pequeno MLP) que converte esses vetores para a dimensão dos tokens do LLM.
3. **LLM:** recebe os tokens visuais junto com os tokens do texto e gera a resposta, token a token.

Os modelos usados neste projeto, **Qwen3-VL-8B-Instruct** e **Qwen3-VL-4B-Instruct** (Qwen Team, fichas no
Hugging Face), seguem esse padrão geral de codificador visual + LLM. Os detalhes de arquitetura estão nas fichas dos
modelos.

### 1.3 Prompting e saída estruturada

- **Prompting zero-shot:** a tarefa é descrita só em texto, sem exemplos e sem ajuste dos pesos. É o modo de uso
  avaliado neste projeto, porque mede o que o modelo já sabe fazer "de fábrica".
- **Saída estruturada:** pedir a resposta num formato fixo, como JSON (`{"present": true}`), torna a resposta
  legível por código. A saída precisa ser **validada**: se o JSON vier quebrado ou com campos faltando, a resposta
  conta como **falha de formato**, e essa falha entra nos resultados.
- **Decodificação determinística:** com temperatura 0 (decodificação gulosa, *greedy*), o modelo escolhe sempre o
  token mais provável, e a mesma entrada dá a mesma saída. Isso é necessário para a reprodutibilidade.

---

## 2. Fichamentos

### 2.1 Redmon et al. (2016) — YOLO

**Referência.** REDMON, J.; DIVVALA, S.; GIRSHICK, R.; FARHADI, A. You Only Look Once: Unified, Real-Time Object
Detection. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016. arXiv:1506.02640.

- **Problema.** Os detectores de objetos da época usavam pipelines de várias etapas (propostas de região seguidas
  de classificação), que são lentos e difíceis de otimizar.
- **Método.** A detecção vira um **único problema de regressão**: uma só rede lê a imagem inteira e prevê, de uma
  vez, caixas e probabilidades de classe (Resumo; Seção 1).
  - A imagem é dividida numa grade S×S. Cada célula prevê B caixas, a confiança de cada uma e C probabilidades de
    classe. No PASCAL VOC, S = 7, B = 2 e C = 20, o que dá uma saída de 7×7×30 (Seção 2).
  - A rede tem 24 camadas convolucionais e 2 totalmente conectadas (Seção 2.1). As 20 primeiras camadas são
    pré-treinadas no ImageNet a 224×224; a detecção usa entrada de 448×448 (Seção 2.2). O Fast YOLO usa 9 camadas
    convolucionais (Seção 2.1).
- **Dados.** PASCAL VOC 2007 e 2012 (Seções 2.2, 4.1 e 4.4).
- **Métricas.** mAP (*mean average precision*) e quadros por segundo (FPS).
- **Resultados** (VOC 2007, Tabela 1):

  | Modelo | mAP | FPS |
  |---|---:|---:|
  | YOLO | 63,4 | 45 |
  | Fast YOLO | 52,7 | 155 |
  | Fast R-CNN | 70,0 | 0,5 |
  | Faster R-CNN VGG-16 | 73,2 | 7 |

  - O YOLO comete menos erros de fundo (falsos positivos no cenário): o Fast R-CNN tem quase 3 vezes mais chance
    de prever fundo como objeto (Seção 4.2).
  - Combinar os dois sobe o Fast R-CNN de 71,8 para 75,0 de mAP (Seção 4.3, Tabela 2).
  - No VOC 2012, o YOLO obtém 57,9 de mAP (Seção 4.4, Tabela 3).
  - Em pinturas (Picasso e People-Art), o YOLO perde menos desempenho que R-CNN e DPM (Seção 4.5).
- **Limitações** (Seção 2.4). Objetos pequenos em grupo, proporções incomuns e localização imprecisa ("nossa
  principal fonte de erro são localizações incorretas").
- **Relação com este projeto.** O YOLO representa a **solução supervisionada clássica** para itens faltantes:
  detectar e contar cada item do pedido. Essa solução exige anotar caixas para cada item de cardápio. Os VLMs
  prometem dispensar esse treino, e este projeto testa se essa promessa se sustenta. A limitação com objetos
  pequenos também importa: acompanhamentos e molhos costumam ser pequenos na foto.

### 2.2 Rokhva, Teimourpour e Soltani (2024) — MobileNetV2 para reconhecimento de comida

**Referência.** ROKHVA, S.; TEIMOURPOUR, B.; SOLTANI, A. H. Computer vision in the food industry: Accurate,
real-time, and automatic food recognition with pretrained MobileNetV2. *Food and Humanity*, v. 3, art. 100378, 2024.
DOI 10.1016/j.foohum.2024.100378 (dados conferidos no Crossref). Versão aberta: arXiv:2405.11621.

- **Problema.** Reconhecer comida com precisão e rapidez, com baixo custo computacional e sem depender de
  aceleradores caros (Resumo; Seção 1).
- **Método.**
  - MobileNetV2 pré-treinada no ImageNet, com a camada de classificação trocada para 11 classes, o que deixa o modelo
    com 2,238 milhões de parâmetros (Seção 2.5). Ajuste fino completo por 30 épocas (Seção 2.6).
  - Treino com SGD (momento 0,9, Nesterov), taxa de aprendizado inicial de 0,001, dividida por 10 a cada 10 épocas,
    e regularização L2 de 0,0001 (Seção 2.7).
  - *Data augmentation* (rotação, espelhamento, variação de cor e apagamento aleatório) só no treino (Seção 2.4).
  - Quatro resoluções testadas (32, 64, 128 e 256 px). Cada configuração foi rodada 5 vezes do zero, e o artigo
    reporta a média (Seções 2.4 e 2.8). O hardware foi uma GPU T4 do Google Colab (Seção 2.2).
- **Dados.** Food-11 (Kaggle): 16.643 imagens em 11 categorias, já divididas em treino, validação e avaliação. O
  conjunto é moderadamente desbalanceado: "Rice" tem 2,8% das imagens, e "Dessert" e "Soup", 15% cada (Seção 2.3,
  Tabela 1).
- **Métricas.** Acurácia e matriz de confusão normalizada. Os autores consideram desnecessários precisão, recall e
  F1, porque o desbalanceamento é moderado (Seção 2.9).
- **Resultados** (subconjunto de avaliação, média de 5 execuções, Tabela 2):

  | Resolução | Acurácia | Velocidade (imagens/s) |
  |---|---:|---:|
  | 32 px | 60,17% | 702,4 |
  | 64 px | 77,46% | 626,7 |
  | 128 px | 88,20% | 452,1 |
  | 256 px | 92,97% | 291,1 |

  - Por classe, a 256 px, a acurácia vai de 84% (Dairy Products) a 99% (Noodles-Pasta, Rice e Soup), sem relação
    clara com o número de imagens da classe (Seção 4.3, Tabela 3).
  - Os autores atribuem os erros a semelhanças de cor e padrão entre categorias, e apresentam isso como hipótese
    (Seção 4.3).
- **Limitações.** Só a acurácia é reportada. As categorias são grossas (11 grupos). A matriz de confusão vem de uma
  única execução (Seção 3). Como trabalhos futuros, os autores sugerem modelos maiores, *ensembles*, destilação de
  conhecimento e tarefas de detecção e segmentação (Seção 4.6).
- **Relação com este projeto.** O artigo serve de **referência de custo e velocidade** para um classificador
  supervisionado leve: cerca de 93% de acurácia e cerca de 291 imagens/s numa T4. O notebook 06 mede o tempo por
  imagem dos VLMs, e essa comparação ajuda a discutir quando um VLM compensa. O artigo também mostra que a cor
  carrega muita informação, e isso motiva o baseline de cor (HSV) do eixo de cozimento.

### 2.3 Koh et al. (2025) — Dados sintéticos com difusão para classificação de comida

**Referência.** KOH, G.; OH, H.-J.; NOH, J.; JEONG, W.-K. Synthetic Data Augmentation using Pre-trained Diffusion
Models for Long-tailed Food Image Classification. arXiv:2506.01368, 2025.

- **Problema.** Datasets de comida têm **cauda longa**: poucas classes com muitas imagens (cabeça) e muitas classes
  com poucas imagens (cauda). Gerar imagens só com um prompt positivo também confunde classes parecidas, como
  biscoitos e cookies (Seção 1).
- **Método (DiSC-DS).**
  - Stable Diffusion v1.4 pré-treinado, sem ajuste fino, com 50 passos de amostragem (Seção 4.1).
  - **Etapa 1:** gera um conjunto de referência com o prompt positivo "A photo of [classe], a type of food." e
    escolhe, para cada classe, a classe mais parecida (maior similaridade de cosseno entre as médias das
    características de uma ResNet-18) para servir de **prompt negativo** (Seção 3.1.1).
  - **Etapa 2:** gera as imagens sintéticas combinando o prompt positivo, para fidelidade, e o negativo, para
    separação entre classes, com diversidade controlada (Seção 3.1.2).
  - O treino mistura imagens reais e sintéticas com Mixup (Seção 3.2).
- **Dados.** Food101-LT (101 classes, de 4 a 750 imagens de treino por classe) e VFN-LT (74 classes, de 1 a 288
  imagens por classe). Classificador ResNet-18 (Seção 4.1).
- **Métricas.** Acurácia top-1, separada em classes da cabeça, da cauda e no geral (Tabela 1).
- **Resultados** (acurácia top-1 em %, Tabela 1):

  | Método | Food101-LT (cabeça / cauda / geral) | VFN-LT (cabeça / cauda / geral) |
  |---|---|---|
  | Linha de base (entropia cruzada) | 65,8 / 20,9 / 33,4 | 62,3 / 24,4 / 35,8 |
  | Segundo melhor (Food1Stage) | 65,7 / 42,9 / 49,3 | 66,0 / 45,1 / 51,2 |
  | DiSC-DS | 68,5 / 45,2 / 51,6 | 73,8 / 52,9 / 59,1 |

  O ganho maior está nas classes da cauda.
- **Limitações.** O artigo não tem uma seção de limitações. Na conclusão, os autores citam reduzir as imagens
  geradas com ruído e estender o método para estimar porções e calorias (Seção 5).
- **Relação com este projeto.** O artigo mostra que um Stable Diffusion pré-treinado gera **imagens de comida
  realistas o bastante para ajudar a treinar um classificador**. Por isso, distinguir uma foto real de uma imagem
  sintética de comida é um problema de verdade. O artigo também motiva o conjunto sintético do notebook 04, gerado
  com Stable Diffusion a partir de classes do Food-101.

### 2.4 Romero-Tapiador et al. (2025) — Os VLMs estão prontos para avaliação alimentar?

**Referência.** ROMERO-TAPIADOR, S.; TOLOSANA, R.; LACRUZ-PLEGUEZUELOS, B.; MARCOS ZAMBRANO, L. J.; BAZÁN, G. X.;
ESPINOSA-SALINAS, I.; FIERREZ, J.; ORTEGA-GARCIA, J.; CARRILLO DE SANTA PAU, E.; MORALES, A. Are Vision-Language
Models Ready for Dietary Assessment? Exploring the Next Frontier in AI-Powered Food Image Recognition.
*IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2025.
DOI 10.1109/CVPRW67362.2025.00047. arXiv:2504.06925.

- **Problema.** Saber se os VLMs conseguem ajudar nutricionistas a reconhecer alimentos em fotos, inclusive o modo
  de preparo (Seção 1).
- **Dados (FoodNExTDB).** 9.263 imagens, das 10.739 coletadas. Cada imagem foi revisada por pelo menos 3 de 7
  nutricionistas, e o conjunto tem mais de 50 mil rótulos. A taxonomia tem 10 categorias, 62 subcategorias e 9
  modos de preparo (Seções 3.1 e 3.2). Os especialistas discordam entre si com frequência sobre o modo de preparo
  (Seção 3.3).
- **Modelos.** Três fechados (GPT-4o, Gemini 2.0 Flash e Claude 3.5 Sonnet) e três abertos (Janus-Pro,
  LLaVA-v1.6-Mistral-7B e Moondream-2B) (Seção 4.1).
- **Protocolo.**
  - Temperatura 0,2, *top-p* de 0,95, até 200 tokens e semente 42 (Seção 4.1).
  - O prompt exige que cada alimento receba uma categoria, uma subcategoria e um modo de preparo da taxonomia, sem
    explicações (Seção 4.2).
  - As saídas não estruturadas dos modelos abertos foram reformatadas pelo GPT-4o (Seção 4.2).
- **Métrica.** O *Expert-Weighted Recall* (EWR) dá a cada rótulo um peso igual à fração de especialistas que
  concordam com ele. O EWR de uma imagem é a soma dos pesos dos rótulos acertados pelo VLM dividida pela soma dos
  pesos dos especialistas (Seção 5.2, Eq. 1).
- **Resultados** (EWR em %, Tabela 1):

  | Modelo | Categoria | + Subcategoria | + Modo de preparo |
  |---|---:|---:|---:|
  | Gemini 2.0 Flash | 85,79 | 74,69 | 50,00 |
  | Claude 3.5 Sonnet | 82,60 | 69,88 | 45,09 |
  | GPT-4o | 80,67 | 69,87 | 42,41 |
  | Moondream-2B | 76,94 | 63,28 | 23,91 |
  | LLaVA-v1.6 | 63,67 | 48,84 | 28,48 |
  | Janus-Pro | 49,39 | 37,42 | 15,30 |

  - Todos os modelos fechados superam todos os abertos em todos os níveis.
  - Todos os modelos caem bastante no nível de modo de preparo (Seção 6.1).
  - Segundo o resumo, os modelos fechados passam de 90% de EWR em imagens de um único alimento.
- **Limitações.** Segundo o resumo, os VLMs têm dificuldade com diferenças sutis de preparo e com alimentos
  visualmente parecidos. As limitações detalhadas nas Seções 7 e 8 e os resultados por modo de preparo (Seção 6.2)
  estão (a verificar).
- **Relação com este projeto.** É o **precedente mais direto**: avalia VLMs em reconhecimento de comida, com saída
  estruturada.
  - Duas lições entram diretamente no protocolo deste projeto. Primeiro, o modo de preparo é a parte mais difícil,
    o que é uma expectativa para o eixo de cozimento. Segundo, os modelos abertos ficaram atrás.
  - Este projeto usa modelos abertos mais recentes (Qwen3-VL) e temperatura 0, em vez de 0,2, para ser
    determinístico.
  - Aqui as falhas de formato contam como erro, em vez de serem reformatadas por outro modelo.

### 2.5 Göz et al. (2026) — Framework híbrido visão-linguagem com consciência de confiança

**Referência.** GÖZ, F.; JAMIL, M.; KAVAK, A.; BAYRAKTAR, S.; DOĞRU, A. C.; SRIVASTAVA, G.; FOTOUHI, H.
A Confidence-Aware Hybrid Vision–Language Framework for Food Recognition and Nutritional Monitoring.
*Nutrients*, v. 18, n. 15, p. 2449, 2026. DOI 10.3390/nu18152449. Licença CC BY.

- **Problema.** Avaliar objetivamente a dieta regional é difícil, por causa de pratos de apresentação complexa e
  da falta de benchmarks específicos de cada cultura (Resumo).
- **Método.**
  - Um classificador local, a **EfficientNetV2-L** (a melhor de sete arquiteturas testadas), reconhece o prato.
  - Quando a confiança fica abaixo de **τ = 0,70**, ou quando o usuário rejeita a classificação, a imagem vai para
    um VLM, o **Gemini 2.5 Flash** (Resumo).
  - O VLM também estima a porção e os nutrientes (Resumo). A escolha de τ no conjunto de validação está (a verificar).
- **Dados.** 40 classes de comida tradicional turca: 14.711 imagens após curadoria (de 22.635 coletadas), sendo
  11.768 de treino e 2.943 de teste. Há também um conjunto externo de 105 fotos de celular (Seção 3.1). Os dados
  não são públicos (a verificar).
- **Resultados** (Resumo).
  - EfficientNetV2-L sozinha: 93,47% de acurácia. Sistema híbrido: 95,50%.
  - Estimativa de porção: erro absoluto médio de 18,42 g. Estimativa de energia: 36,75 kcal.
  - Os resultados detalhados por tabela, como a fração de casos enviados ao VLM e o desempenho no conjunto externo,
    estão (a verificar).
- **Limitações.** Estão (a verificar) no texto completo. Pelo que foi possível ler: só 40 categorias turcas, nenhum
  prato misto e um conjunto externo pequeno.
- **Relação com este projeto.** O artigo propõe o VLM como **segundo estágio**, acionado só quando o modelo
  supervisionado está inseguro, e não como substituto. Essa arquitetura é uma resposta possível à pergunta de
  viabilidade, e o notebook 06 discute o custo (tempo e memória) que justifica um uso seletivo do VLM.

---

## 3. Síntese comparativa

| Trabalho | Tarefa | Modelo(s) | Dados | Métricas | O que traz para este projeto |
|---|---|---|---|---|---|
| Redmon et al. (2016) | Detecção de objetos | YOLO (CNN de estágio único) | PASCAL VOC | mAP, FPS | Alternativa supervisionada para contar itens; dificuldade com objetos pequenos |
| Rokhva et al. (2024) | Classificação de comida | MobileNetV2 (transfer learning) | Food-11 | Acurácia, matriz de confusão | Referência de custo e velocidade supervisionados; importância da cor |
| Koh et al. (2025) | Classificação com cauda longa | SD v1.4 + ResNet-18 | Food101-LT, VFN-LT | Top-1 (cabeça / cauda / geral) | Imagens sintéticas de comida são realistas: motiva o eixo de imagens geradas por IA |
| Romero-Tapiador et al. (2025) | Reconhecimento e modo de preparo | 6 VLMs (3 fechados, 3 abertos) | FoodNExTDB | EWR | Precedente direto; o preparo é difícil; os modelos abertos ficam atrás |
| Göz et al. (2026) | Classificação e nutrição | EfficientNetV2-L + Gemini 2.5 Flash | 40 pratos turcos | Acurácia, erro médio absoluto | VLM como segundo estágio por confiança |

### 3.1 O que a literatura lida deixa em aberto

- Entre os cinco trabalhos, **só Romero-Tapiador et al. (2025)** avaliam VLMs sistematicamente, e só em
  reconhecimento e modo de preparo. Göz et al. (2026) usam um VLM como componente, sem avaliá-lo isoladamente
  contra alternativas.
- **Nenhum** dos cinco avalia VLMs em **itens faltantes**, em **detecção de imagens geradas por IA** ou em
  **frescor**, nem compara esses problemas num mesmo protocolo. Essa é a lacuna que este projeto explora, nos
  limites desta revisão (cinco artigos).
- A literatura sugere duas hipóteses para testar:
  1. tarefas que dependem de detalhes visuais finos, como o modo de preparo e objetos pequenos, devem ser as mais
     difíceis para os VLMs;
  2. os VLMs tendem a ser mais lentos e caros que classificadores supervisionados leves, o que favorece usá-los de
     forma seletiva.

### 3.2 Referência adicional, usada no notebook 04

O baseline de frequência do eixo de imagens geradas por IA segue Durall, Keuper e Keuper (2020). Eles mostram que
redes geradoras baseadas em convoluções com *upsampling* não reproduzem a distribuição espectral das imagens naturais,
e medem essa diferença com a integração azimutal do espectro de potência da transformada de Fourier, o mesmo atributo
usado no notebook 04. Os resultados do projeto (comparação com o VLM e entre geradores) estão em
[`resultados.md`](resultados.md).

---

## Referências

- DURALL, R.; KEUPER, M.; KEUPER, J. Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing
  to Reproduce Spectral Distributions. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*,
  p. 7890–7899, 2020. arXiv:2003.01826.
- GÖZ, F. et al. A Confidence-Aware Hybrid Vision–Language Framework for Food Recognition and Nutritional
  Monitoring. *Nutrients*, v. 18, n. 15, p. 2449, 2026. DOI 10.3390/nu18152449.
- KOH, G.; OH, H.-J.; NOH, J.; JEONG, W.-K. Synthetic Data Augmentation using Pre-trained Diffusion Models for
  Long-tailed Food Image Classification. arXiv:2506.01368, 2025.
- LIU, H.; LI, C.; WU, Q.; LEE, Y. J. Visual Instruction Tuning. *Advances in Neural Information Processing Systems
  (NeurIPS)*, 2023. arXiv:2304.08485.
- QWEN TEAM. Qwen3-VL-8B-Instruct e Qwen3-VL-4B-Instruct. Fichas dos modelos no Hugging Face, 2025.
  https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- RADFORD, A. et al. Learning Transferable Visual Models From Natural Language Supervision. arXiv:2103.00020, 2021.
- REDMON, J.; DIVVALA, S.; GIRSHICK, R.; FARHADI, A. You Only Look Once: Unified, Real-Time Object Detection.
  *CVPR*, 2016. arXiv:1506.02640.
- ROKHVA, S.; TEIMOURPOUR, B.; SOLTANI, A. H. Computer vision in the food industry: Accurate, real-time, and
  automatic food recognition with pretrained MobileNetV2. *Food and Humanity*, v. 3, art. 100378, 2024.
  DOI 10.1016/j.foohum.2024.100378.
- ROMERO-TAPIADOR, S. et al. Are Vision-Language Models Ready for Dietary Assessment? Exploring the Next Frontier in
  AI-Powered Food Image Recognition. *CVPR Workshops*, 2025. DOI 10.1109/CVPRW67362.2025.00047.
