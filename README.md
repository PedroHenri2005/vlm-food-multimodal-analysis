# Análise multimodal com Vision-Language Models em food delivery

> **Em construção.** Este README é provisório e será substituído pela versão final, com resultados.

Projeto de pesquisa da disciplina MAC0215 (Atividade Curricular em Pesquisa), IME-USP, 2º semestre de 2026.

## Pergunta

**Os Vision-Language Models (VLMs) são viáveis para analisar imagens de comida em situações típicas de food
delivery?**

A pergunta é estudada com **datasets públicos** em uma base comum e três eixos:

- **Reconhecimento de comida (base):** o VLM identifica o prato sem treinamento específico (zero-shot)?
- **Itens faltantes:** o VLM percebe que um item esperado não está na foto?
- **Imagens geradas por IA:** o VLM distingue uma foto real de uma imagem sintética de comida?
- **Cozimento e qualidade:** o VLM reconhece o ponto de cozimento ou um alimento estragado?

## Estrutura

```
├── docs/        # cronograma, literatura, datasets e resultados
├── notebooks/   # um notebook por etapa (01 a 06)
├── results/     # tabelas (CSV) geradas pelos notebooks
└── figures/     # figuras (PNG) geradas pelos notebooks
```

Os notebooks rodam no Google Colab (GPU) ou localmente. As dependências estão em `requirements.txt`. Nenhum
dataset é versionado: os notebooks baixam os dados.
