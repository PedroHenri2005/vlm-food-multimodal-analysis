# Resultados e discussão de viabilidade

Este documento resume os resultados dos notebooks 02 a 06 e discute a pergunta do projeto: **os VLMs são viáveis
para analisar imagens de comida em situações típicas de food delivery?**

**Como ler.** Todos os números vêm dos arquivos em [`results/`](../results/), indicados em cada seção. As acurácias
trazem o intervalo de confiança de Wilson de 95% entre colchetes. Os modelos são o **Qwen3-VL-8B-Instruct** e o
**Qwen3-VL-4B-Instruct**, usados **sem treino** (zero-shot), com decodificação gulosa e saída em JSON. Em todas as
tarefas, 100% das respostas vieram em JSON válido.

---

## 1. Visão geral

| Tarefa | Acaso | 8B | 4B | Baseline treinado |
|---|---:|---:|---:|---:|
| Reconhecimento · Food-101 (top-1, 101 classes) | 1% | 92,1% [85,1; 95,9] | 94,1% [87,6; 97,2] | — |
| Item faltante · Brazilian · blackout | 50% | 88,5% [83,0; 92,3] | 89,6% [84,3; 93,2] | — |
| Item faltante · Brazilian · inpainting | 50% | 87,9% [82,4; 91,9] | 90,7% [85,6; 94,1] | — |
| Item faltante · FoodSeg103 · blackout | 50% | 79,6% [72,2; 85,4] | 79,6% [72,2; 85,4] | — |
| Item faltante · FoodSeg103 · inpainting | 50% | 82,4% [75,3; 87,8] | 82,4% [75,3; 87,8] | — |
| Imagem de IA · Food-101 × SDXL | 50% | 87,5% [82,2; 91,4] | 94,0% [89,8; 96,5] | 89,5% (frequência) |
| Imagem de IA · AiGen-FoodReview (DALL-E 2) | 50% | 52,5% [45,6; 59,3] | 58,0% [51,1; 64,6] | 86,5% (frequência) |
| Ponto da carne (6 níveis) | 16,7% | 19,6% [13,1; 28,4] | 16,7% [10,7; 25,1] | 35,3% (cor HSV) |
| Fruta fresca × estragada | 50% | 91,7% [84,4; 95,7] | 86,5% [78,2; 91,9] | 81,3% (cor HSV) |

Fonte: [`06_benchmark_summary.csv`](../results/06_benchmark_summary.csv). As acurácias foram recalculadas no
notebook 06 a partir das previsões e conferem com as tabelas dos notebooks de origem.

![Benchmark](../figures/06_benchmark_accuracy.png)

---

## 2. Resultados por eixo

### 2.1 Reconhecimento de comida (notebook 02)

Com a lista das 101 classes no prompt, os dois modelos acertaram o prato em mais de 90% das imagens (top-3: 96,0% e
98,0%). Os erros são, em boa parte, entre pratos parecidos (*prime rib* → *steak*, *ramen* → *pho*), e metade deles
tinha a classe certa no top-3. Fonte: [`02_food101_metrics.csv`](../results/02_food101_metrics.csv) e
[`02_food101_confusions.csv`](../results/02_food101_confusions.csv).

**Leitura:** reconhecer o prato inteiro é a tarefa "fácil" dos VLMs, coerente com Romero-Tapiador et al. (2025), em
que os melhores modelos passaram de 90% em imagens com um único alimento.

### 2.2 Itens faltantes (notebook 03)

Um item com máscara conhecida foi removido por *pixel zeroing* (blackout) ou por *inpainting*, e o VLM respondeu se o
item estava presente, na foto original e na editada, em chamadas independentes.

- **O VLM percebe a remoção:** o recall foi de 94,5% a 98,9% no Brazilian Food Images e de 85,9% a 91,5% no FoodSeg103.
- **O ponto fraco é o alarme falso:** nas fotos **originais**, os modelos disseram "presente" em só 81% a 82% dos casos
  (Brazilian) e 73% (FoodSeg103). Por isso, os pares totalmente corretos (original e editada) ficam em 76% a 81% e
  em 59% a 65%. Os alarmes falsos se concentram em itens difíceis de reconhecer pelo nome (*cassava*, *breaded steak*;
  no FoodSeg103, rótulos como *chicken duck*), e não nos de pior segmentação.
- **Segmentação:** o SAM, com a caixa da referência como prompt (um limite superior), teve mIoU de 0,911 no Brazilian
  e de 0,766 no FoodSeg103.

Fontes: [`03_metrics.csv`](../results/03_metrics.csv), [`03_predictions.csv`](../results/03_predictions.csv) e
[`03_sam_iou.csv`](../results/03_sam_iou.csv).

### 2.3 Imagens geradas por IA (notebook 04)

- **A armadilha dos metadados:** nos arquivos brutos, regras triviais ("não é JPEG → gerada") acertam 100% sem olhar a
  imagem. Depois de normalizar formato, tamanho e metadados, caem para 50%. Toda a avaliação usa as imagens
  normalizadas.
- **O VLM depende do gerador:** acerta 87,5% (8B) e 94,0% (4B) nas imagens do SDXL, mas fica perto do acaso nas do
  DALL-E 2 (52,5% e 58,0%), por um viés forte para "real": o 8B chamou de "IA" só 2,5% das imagens do AiGen. As poucas
  imagens do DALL-E 2 detectadas são, em geral, as que têm texto embaralhado.
- **O baseline de frequência** (espectro radial, na linha de Durall et al., 2020) acerta 89,5% e 86,5% quando treinado
  no próprio dataset, mas só 57,0% quando treinado num gerador e testado no outro.

Fontes: [`04_baseline_metrics.csv`](../results/04_baseline_metrics.csv),
[`04_vlm_metrics.csv`](../results/04_vlm_metrics.csv) e [`04_raw_metadata.csv`](../results/04_raw_metadata.csv).

### 2.4 Cozimento e qualidade (notebook 05)

- **Ponto da carne:** o VLM respondeu *medium rare* em 92 de 102 recortes (8B) e em 101 de 102 (4B), e ficou no nível do
  acaso. Ele tende a dizer que a carne está mais crua do que está. O baseline de cor HSV treinado chega a 35,3%
  (73,5% aceitando o ponto vizinho).
- **Frutas:** o VLM supera o baseline de cor treinado (91,7% no 8B contra 81,3%), quase sem alarmes falsos.

Fontes: [`05_metrics.csv`](../results/05_metrics.csv) e [`05_predictions.csv`](../results/05_predictions.csv).

### 2.5 Sensibilidade ao prompt (notebooks 04 a 06)

Para saber se as duas falhas vinham do modelo ou da formulação do prompt, repetimos as duas tarefas com variações do
prompt, nas mesmas imagens e com os dois modelos. O resultado oficial continua sendo o do prompt original (P0), fixado
antes de ver os resultados.

- **Ponto da carne.** O prompt original trazia o valor *medium rare* no exemplo de formato da resposta, o que ancora
  parte das respostas: no 8B, só trocar o exemplo por um neutro reduziu as respostas *medium rare* de 90,2% para
  58,8%. Mas a acurácia mudou pouco (de 19,6% para 21,6%). O melhor caso foi o 8B com a definição de cada ponto:
  30,4% [22,3; 39,9], sem diferença significativa em relação ao P0 (p = 0,061) e ainda abaixo do baseline de cor
  (35,3%). O 4B continuou
  concentrado em *medium rare* em todas as variações (66,7% a 99,0% das respostas), com acurácia de 16,7% a 22,5%.
- **AiGen-FoodReview.** Nenhuma das três variações (ordem invertida, procurar sinais de geração, informar que metade
  das imagens é gerada) reduziu o viés para "real": no 8B, a acurácia ficou entre 51,0% e 54,5%; no 4B, duas
  variações pioraram o resultado (53,5% e 53,0%, contra 58,0%; p = 0,049 e 0,021 antes da correção).
- Nenhuma das 14 comparações com o P0 sobrevive à correção de Bonferroni. **As duas falhas são do modelo, e não do
  prompt.**

Fontes: [`06_prompt_sensitivity.csv`](../results/06_prompt_sensitivity.csv),
[`05_prompt_sensitivity.csv`](../results/05_prompt_sensitivity.csv) e
[`04_prompt_sensitivity.csv`](../results/04_prompt_sensitivity.csv).

![Sensibilidade ao prompt](../figures/06_prompt_sensitivity.png)

---

## 3. Discussão: onde os VLMs são viáveis

**O padrão.** Os VLMs vão bem quando a resposta está **visível e tem nome**: o prato, um item que sumiu de um prato,
mofo ou manchas numa fruta. São coisas que um modelo treinado em imagens e textos da internet aprendeu a descrever.
Eles falham em dois tipos de tarefa:

1. **Gradações finas sem referência**, como o ponto da carne. A diferença entre pontos vizinhos é uma mudança sutil de
   cor, e o modelo, sem uma escala de comparação, cai numa resposta "padrão". É o mesmo padrão relatado por
   Romero-Tapiador et al. (2025), em que o modo de preparo foi a parte mais difícil para todos os VLMs.
2. **Detecção de imagens geradas por IA.** O VLM não tem uma noção geral de "imagem sintética": ele reconhece um
   estilo (as imagens do SDXL têm cara de foto de banco de imagens) ou defeitos evidentes (texto embaralhado). Quando
   o gerador e o estilo mudam, ele deixa passar quase tudo.

**VLM × baselines treinados.** Um baseline simples, treinado com rótulos do próprio dataset, ganha do VLM nas tarefas
em que ele falha (ponto da carne e DALL-E 2), empata no SDXL e perde nas frutas. Isso sugere um uso complementar,
como em Göz et al. (2026): um modelo especializado para a tarefa fina e o VLM para o que exige entendimento geral da
cena.

**8B × 4B.** Em 7 das 9 tarefas, a diferença entre os dois não é significativa. As duas diferenças significativas
(p = 0,029 e 0,019, McNemar) estão no eixo de imagens de IA e são a favor do 4B. Com 9 comparações, a correção de
Bonferroni (limiar de 0,05 / 9 ≈ 0,006) não manteria nenhuma das duas; o que sugere um padrão é elas estarem no mesmo
eixo e na mesma direção. Em nenhuma tarefa o 8B foi significativamente melhor. Fonte:
[`06_model_comparison.csv`](../results/06_model_comparison.csv).

**Custo.** O 4B ocupa metade da memória de GPU (8,9 GB contra 17,5 GB de pesos), o que permite rodá-lo em GPUs de
16 GB, como a T4, em que o 8B não cabe. O tempo por imagem depende da GPU: numa A100, os dois levaram praticamente o
mesmo tempo (razão 4B/8B de 0,98 a 1,01); numa L4, o 4B foi de 24% a 32% mais rápido. Os tempos ficaram entre 0,36 s
e 1,06 s por imagem (mediana), ou seja, de 1 a 3 imagens por segundo, uma por vez. Como ordem de grandeza, a
MobileNetV2 de Rokhva et al. (2024) classifica cerca de 291 imagens por segundo numa T4 (outra tarefa, outra GPU e
em lote): um classificador especializado é duas ordens de grandeza mais barato, mas só faz a tarefa para a qual foi
treinado. Fonte: [`06_cost_summary.csv`](../results/06_cost_summary.csv).

**Resposta à pergunta.** Sim, os VLMs são viáveis, sem treino, para **reconhecer pratos, perceber itens faltantes e
identificar alimentos claramente estragados**, com a ressalva de que, nos itens faltantes, cerca de 1 em cada 5 fotos
corretas recebe um alarme falso. Não são viáveis, neste formato, como **detectores de imagens geradas por IA** nem para
**avaliar o ponto de cozimento**. O **Qwen3-VL-4B** é a melhor escolha de custo-benefício entre os dois.

---

## 4. Limitações

- **Amostras pequenas:** de 96 a 200 imagens por tarefa; os intervalos de confiança têm de ±5 a ±10 pontos.
- **Dados públicos e edições sintéticas:** nenhuma tarefa usa fotos reais de pedidos. Os itens faltantes são
  removidos artificialmente, e as imagens de IA vêm de dois geradores específicos.
- **Um prompt oficial por tarefa:** a sensibilidade ao prompt foi testada só nas duas tarefas em que os VLMs
  falharam. No ponto da carne, o prompt original tinha um exemplo de formato que ancorava as respostas (seção 2.5).
- **Uma família de modelos:** só o Qwen3-VL, em dois tamanhos.
- **Confundidores conhecidos:** o estilo das imagens do SDXL; a baixa resolução dos recortes do steak; o fundo de
  estúdio das frutas; rótulos comunitários no steak_doneness.
- **Custo:** medido em duas GPUs (A100 e L4), uma imagem por vez, sem otimizações de inferência.

## 5. Próximos passos

1. **Sensibilidade ao prompt em todas as tarefas**, e não só nas duas que falharam, com exemplos de formato neutros
   desde o início.
2. **Outras famílias de VLMs**, abertas e comerciais, para saber se os padrões se repetem.
3. **Fotos reais** de pedidos e de pratos servidos, com rótulos de especialistas.
4. **Poucos exemplos ou ajuste fino** (*few-shot* ou *fine-tuning*) nas tarefas em que o zero-shot falha.
5. **Pipeline híbrido** com roteamento por confiança, como em Göz et al. (2026): um classificador especializado
   decide quando tem confiança, e o VLM entra nos casos difíceis ou que exigem entendimento da cena.
