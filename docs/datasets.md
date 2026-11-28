# Datasets e modelos

Todos os dados usados neste projeto são **públicos**. **Nenhum dataset é versionado** neste repositório: cada
notebook baixa o que precisa para uma pasta de dados temporária (ou para o Google Drive, se os dados forem
reutilizados entre sessões).

As licenças e o acesso foram conferidos em 28/11/2026. Quando um tamanho ainda não foi medido, ele está marcado
como **(medido no notebook 01)**.

## Resumo

| Eixo | Dataset | Papel | Licença | Notebook |
|---|---|---|---|---|
| Reconhecimento | Food-101 | principal | uso científico (ver ressalva) | 01, 02, 04 |
| Itens faltantes | Brazilian Food Images | principal | CC BY 4.0 | 01, 03 |
| Itens faltantes | FoodSeg103 | generalização | Apache-2.0 | 01, 03 |
| Imagens geradas por IA | Conjunto sintético próprio (a partir do Food-101) | principal | gerado no projeto | 04 |
| Imagens geradas por IA | AiGen-FoodReview | generalização | MIT | 04 |
| Cozimento e qualidade | steak_doneness (Roboflow Universe) | principal | CC BY 4.0 | 01, 05 |
| Cozimento e qualidade | Fresh and Rotten Fruits | generalização | CC BY 4.0 | 01, 05 |

---

## Food-101

- **Fonte:** Hugging Face, [`ethz/food101`](https://huggingface.co/datasets/ethz/food101).
- **Conteúdo:** 101 classes de pratos, 101.000 imagens (75.750 de treino e 25.250 de validação/teste). Lado maior
  de até 512 px. Formato parquet, cerca de 5,06 GB no total.
- **Licença:** o campo de licença do Hugging Face diz "unknown". Segundo a ficha, as imagens vêm do Foodspotting e
  não pertencem aos autores. O uso além do *fair use* científico precisa ser negociado com os donos das fotos.
  **Este projeto usa o dataset só para pesquisa acadêmica, numa pequena amostra.**
- **Citação:** BOSSARD, L.; GUILLAUMIN, M.; VAN GOOL, L. Food-101 — Mining Discriminative Components with Random
  Forests. *European Conference on Computer Vision (ECCV)*, 2014.
- **Uso:** amostra estratificada para o reconhecimento zero-shot (notebook 02), fonte das imagens reais e das
  classes do conjunto sintético (notebook 04) e análise exploratória (notebook 01).
- **Download:** a biblioteca `datasets` lê só a partição e as amostras necessárias.

## Brazilian Food Images

- **Fonte:** Mendeley Data, [doi:10.17632/7n36jtcpv3.2](https://data.mendeley.com/datasets/7n36jtcpv3/2), versão 2,
  publicada em 02/05/2023.
- **Conteúdo:** 20 classes de pratos brasileiros. Cada imagem do `training_set` tem uma máscara de segmentação de
  referência de **um** ingrediente (a classe da pasta): são 915 pares imagem-máscara, de 16 a 97 por classe. O
  `test_set` tem 160 imagens sem máscara. O zip tem cerca de 130 MB. As imagens têm 512×512 px, com fundo preto
  (`results/eda_inventory.csv` e `results/eda_image_summary.csv`).
- **Licença:** CC BY 4.0.
- **Citação:** DE CARVALHO, M. A. Brazilian food images. Mendeley Data, v2, 2023. doi:10.17632/7n36jtcpv3.2.
- **Uso:** segmentação com SAM comparada às máscaras de referência, omissão sintética do item e avaliação do VLM
  (notebook 03).
- **Download:** pelo link público do Mendeley. Se o download automático falhar, o "Como rodar" do notebook explica
  como colocar uma cópia no Google Drive.
- **Modificações:** as imagens são alteradas só durante a execução (remoção do item por *pixel zeroing* ou
  *inpainting*), para fins de pesquisa. Nenhuma imagem alterada é redistribuída.

## FoodSeg103

- **Fonte:** Hugging Face, [`EduardoPacheco/FoodSeg103`](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103).
- **Conteúdo:** 7.118 imagens (4.983 de treino e 2.135 de validação), com máscaras de segmentação semântica em 103
  categorias de alimentos mais o fundo, e a lista de classes presentes em cada imagem. Formato parquet, 1,25 GB.
- **Licença:** Apache-2.0, segundo a ficha do Hugging Face.
- **Citação:** WU, X.; FU, X.; LIU, Y.; LIM, E.-P.; HOI, S. C. H.; SUN, Q. A Large-Scale Benchmark for Food Image
  Segmentation. *ACM International Conference on Multimedia*, 2021. arXiv:2105.05409.
- **Uso:** generalização do eixo de itens faltantes (notebook 03). Em cada imagem, um item é removido e o protocolo
  do Brazilian Food Images é repetido.

## Conjunto sintético próprio (imagens geradas por IA)

- **Fonte:** gerado no notebook 04 com o Stable Diffusion XL (`stabilityai/stable-diffusion-xl-base-1.0`): 100
  imagens, uma para cada uma de 100 classes do Food-101 sorteadas com a semente 100, a partir do prompt *"a photo of
  {prato}, food photography"*, com 1.024 px, 30 passos e uma semente fixa por imagem.
- **Cuidado de método:** as imagens geradas são salvas em **JPEG, com o mesmo tamanho e a mesma qualidade** das
  imagens reais do Food-101. Sem isso, um classificador (ou o baseline de metadados e frequência) poderia aprender
  a diferença de formato, e não a diferença entre foto real e imagem gerada.
- **Por que não o FoodFake-30K:** ver "Considerados e descartados", abaixo.

## AiGen-FoodReview

- **Fonte:** Zenodo, [doi:10.5281/zenodo.10511456](https://zenodo.org/records/10511456), versão 1, de 14/01/2024.
- **Conteúdo:** pares de avaliação de restaurante + imagem, autênticos ou gerados por máquina, com o rótulo binário
  `label` (0 = autêntico, 1 = gerado). Arquivos: `images.zip` (1,3 GB) e `train/val/test.csv`. Segundo os autores,
  os textos foram gerados com GPT-4-Turbo e as imagens com DALL-E 2. Há cerca de 20 mil pares (o número exato
  difere entre versões do artigo).
- **Licença:** MIT.
- **Citação:** GAMBETTI, A.; HAN, Q. AiGen-FoodReview: A Multimodal Dataset of Machine-Generated Restaurant Reviews
  and Images on Social Media. *ICWSM*, 2024. arXiv:2401.08825.
- **Uso:** generalização do eixo de imagens geradas por IA (notebook 04). Usamos só as imagens.
- **Ressalva:** são fotos de restaurante, e **algumas podem mostrar pessoas**. Elas podem entrar na avaliação, mas
  as galerias só mostram imagens conferidas manualmente.

## steak_doneness (Roboflow Universe)

- **Fonte:** Roboflow Universe,
  [`steakrecognition-aytoh/steak_doneness`](https://universe.roboflow.com/steakrecognition-aytoh/steak_doneness).
- **Conteúdo:** 1.234 imagens de carne (640×640 px) com 6 classes de ponto (*blue rare*, *rare*, *medium rare*,
  *medium*, *medium well* e *well done*). O projeto é de **detecção**: cada região tem uma caixa (exportada em
  formato COCO), e uma imagem pode ter várias regiões. São 4.296 regiões anotadas, com 2 regiões por imagem na
  mediana (`results/eda_inventory.csv` e `results/eda_mask_coverage.csv`).
- **Licença:** CC BY 4.0.
- **Citação:** steakrecognition. steak_doneness Dataset. Roboflow Universe, Roboflow, nov. 2024. Disponível em:
  https://universe.roboflow.com/steakrecognition-aytoh/steak_doneness. Acesso em: 28 nov. 2026.
- **Download:** o projeto original não tem versão publicada para download. Por isso, o notebook 05 baixa uma
  **cópia (fork) sem alterações**: o projeto `steak_doneness-i1lry`, versão 1, no workspace `pedropesquisa`, com
  as mesmas 1.234 imagens, **sem pré-processamento e sem augmentation**.
  - O download exige uma chave de API do Roboflow, que o notebook pede na hora (sem salvar nem imprimir), só se os
    dados ainda não estiverem no Drive.
  - Para reproduzir, use a sua própria chave gratuita.
- **Uso:** eixo de cozimento (notebook 05).
- **Ressalvas:** algumas fotos mostram pessoas, que não aparecem nas galerias. Algumas imagens têm marcas d'água.
  O notebook 05 define se o VLM vê o recorte da região anotada ou a imagem inteira.

## Fresh and Rotten Fruits

- **Fonte:** Mendeley Data, [doi:10.17632/bdd69gyhv8.1](https://data.mendeley.com/datasets/bdd69gyhv8/1), versão 1,
  publicada em 08/04/2022.
- **Conteúdo:** 16 classes (fresca ou estragada para maçã, banana, laranja, uva, goiaba, jujuba, romã e morango),
  com 3.200 imagens originais e 12.335 aumentadas.
- **Licença:** CC BY 4.0.
- **Citação:** SULTANA, N.; JAHAN, M.; UDDIN, M. S. Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of
  Fruit Quality. Mendeley Data, v1, 2022. doi:10.17632/bdd69gyhv8.1.
- **Uso:** generalização do eixo de qualidade, com fresco × estragado (notebook 05). **Usamos só as imagens
  originais**: as aumentadas são variações das originais e inflariam a amostra com imagens quase repetidas.

---

## Considerados e descartados

| Dataset | Motivo |
|---|---|
| FoodFake-30K (IEEE DataPort, CC BY 4.0, 30 mil imagens, 27 GB) | O download exige assinatura paga do IEEE DataPort. Foi substituído pelo conjunto sintético próprio. |

---

## Modelos

| Modelo | Uso | Licença | Referência |
|---|---|---|---|
| [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | VLM principal (notebooks 02 a 05) | Apache-2.0 | Qwen Team, ficha do modelo, 2025 |
| [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | VLM de comparação (notebooks 02 a 05) | Apache-2.0 | Qwen Team, ficha do modelo, 2025 |
| Segment Anything, ViT-H ([repositório](https://github.com/facebookresearch/segment-anything)) | Segmentação dos itens (notebook 03) | Apache-2.0 | Kirillov et al., Segment Anything, arXiv:2304.02643, 2023 |
| [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | Inpainting (notebook 03), espelho do repositório original descontinuado | CreativeML OpenRAIL-M | Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022 |
| [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Conjunto sintético: 100 imagens, 1.024 px, 30 passos (notebook 04) | CreativeML OpenRAIL++-M | Podell et al., SDXL, arXiv:2307.01952, 2023 |

As versões exatas das bibliotecas usadas ficam anotadas na Sessão 0 de cada notebook.
