"""Gera as tabelas e as macros numéricas do relatório a partir de results/ e docs/cronograma.md.

Uso (da raiz do repositório ou de dentro de relatorio/):
    python relatorio/gerar_tabelas.py

Saídas (em relatorio/):
    tabelas/historico.tex   histórico de atividades (uma tabela por mês), a partir de docs/cronograma.md
    tabelas/benchmark.tex   tabela única do benchmark (acurácias com Wilson 95%, acaso, baseline, McNemar)
    tabelas/custo.tex       custo por notebook, modelo e GPU
    tabelas/numeros.tex     macros LaTeX com os números citados no texto (\\accRecOito etc.)
    figuras/                cópia das figuras usadas (ignorada no Git; necessária para o Overleaf)

Só usa a biblioteca padrão do Python. Os intervalos de Wilson são recalculados com precisão completa a partir de
k (acertos) e n, para não arredondar duas vezes os valores já arredondados dos CSVs.
"""
import csv
import re
import shutil
from decimal import ROUND_HALF_UP, Decimal
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
OUT_TAB, OUT_FIG = HERE / "tabelas", HERE / "figuras"
Z95 = 1.959964

FIGURES_USED = ["06_benchmark_accuracy.png", "06_benchmark_normalized.png", "06_cost.png",
                "eda_mask_coverage.png", "eda_hsv_steak.png", "02_food101_accuracy.png",
                "03_edit_examples.png", "03_accuracy_by_condition.png", "03_sam_miou_by_class.png",
                "04_examples.png", "04_comparison.png", "04_frequency_spectra.png",
                "05_steak_examples.png", "05_steak_confusion.png", "05_comparison.png"]

# chave da tarefa no CSV do notebook 06 -> (nome curto para macros, rótulo na tabela)
TASKS = {
    "Reconhecimento · Food-101 (101 classes)": ("Rec", "Reconhecimento · Food-101 (top-1, 101 classes)"),
    "Item faltante · Brazilian · blackout": ("BrzBk", "Item faltante · Brazilian · blackout"),
    "Item faltante · Brazilian · inpainting": ("BrzIn", "Item faltante · Brazilian · inpainting"),
    "Item faltante · FoodSeg103 · blackout": ("FsBk", "Item faltante · FoodSeg103 · blackout"),
    "Item faltante · FoodSeg103 · inpainting": ("FsIn", "Item faltante · FoodSeg103 · inpainting"),
    "Imagem de IA · Food-101 × SDXL": ("Sdxl", "Imagem de IA · Food-101 × SDXL"),
    "Imagem de IA · AiGen (DALL-E 2)": ("Aigen", "Imagem de IA · AiGen-FoodReview (DALL-E 2)"),
    "Ponto da carne · 6 níveis": ("Steak", "Ponto da carne (6 níveis)"),
    "Fruta fresca × estragada": ("Frutas", "Fruta fresca × estragada"),
}
MODEL_KEY = {"qwen3-vl-8b": "Oito", "qwen3-vl-4b": "Quatro"}


def wilson(k, n, z=Z95):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(x, digits=1):
    """Porcentagem com vírgula decimal, arredondamento 'meio para cima' (ex.: 0.8125 -> 81,3)."""
    q = Decimal(repr(100 * x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return str(q).replace(".", ",")


def num(x, digits=2):
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return str(q).replace(".", ",")


UNICODE = {"×": r"$\times$", "·": r"\textperiodcentered{}", "→": r"$\to$", "±": r"$\pm$", "≈": r"$\approx$",
           "≥": r"$\geq$", "≤": r"$\leq$"}


def tex(s):
    """Escapa texto simples para LaTeX (pdflatex) e troca os símbolos Unicode que o pdflatex não aceita."""
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    for a, b in UNICODE.items():
        s = s.replace(a, b)
    return s


def md_to_tex(s):
    """Converte o markdown simples do cronograma: links, `código` e **negrito**."""
    s = re.sub(r"\[`?([^\]`]+)`?\]\([^)]*\)", r"`\1`", s)  # [`x`](y) -> `x`
    parts = re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", s)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`"):
            out.append(r"\texttt{" + tex(p[1:-1]) + "}")
        elif p.startswith("**") and p.endswith("**"):
            out.append(r"\textbf{" + tex(p[2:-2]) + "}")
        else:
            out.append(tex(p))
    return "".join(out)


def read_csv(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- histórico (cronograma)
def build_history():
    text = (ROOT / "docs" / "cronograma.md").read_text(encoding="utf-8")
    blocks = re.split(r"\n## ", text)[1:]
    lines, total = [], 0
    for b in blocks:
        head = b.splitlines()[0]  # ex.: "Agosto — 20 h"
        month = head.split("—")[0].strip()
        desc = b.splitlines()[1].strip()
        rows = [l for l in b.splitlines() if l.startswith("| ") and not l.startswith("| Tarefa")]
        body, sub = [], 0
        for l in rows:
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            if "Subtotal" in cells[0]:
                continue
            task, hours, art = cells[0], int(cells[1]), cells[2]
            sub += hours
            body.append(f"{md_to_tex(task)} & {hours} & {md_to_tex(art)} \\\\")
        total += sub
        lines += [r"\begin{table}[htbp]", r"\centering\small",
                  rf"\caption{{Histórico de atividades: {tex(month.lower())} ({sub} h). {tex(desc)}}}",
                  rf"\label{{tab:hist-{month.lower()}}}",
                  r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}X r >{\raggedright\arraybackslash}p{5.2cm}}",
                  r"\toprule", r"\textbf{Tarefa} & \textbf{Horas} & \textbf{Artefato no repositório} \\", r"\midrule",
                  *body, r"\midrule", rf"\textbf{{Subtotal}} & \textbf{{{sub}}} & \\", r"\bottomrule",
                  r"\end{tabularx}", r"\end{table}", ""]
    (OUT_TAB / "historico.tex").write_text("\n".join(lines), encoding="utf-8")
    return total


# ---------------------------------------------------------------- benchmark e macros
def build_benchmark(macros):
    rows = read_csv("06_benchmark_summary.csv")
    by_task = {}
    for r in rows:
        by_task.setdefault(r["tarefa"], {})[r["model"]] = r
    body = []
    for task, (key, label) in TASKS.items():
        cell, first = [], None
        for model in ("qwen3-vl-8b", "qwen3-vl-4b"):
            r = by_task[task][model]
            first = first or r
            n = int(r["n"])
            k = round(float(r["accuracy"]) * n)
            lo, hi = wilson(k, n)
            mk = MODEL_KEY[model]
            macros[f"acc{key}{mk}"] = pct(k / n) + r"\%"
            macros[f"ci{key}{mk}"] = f"[{pct(lo)}; {pct(hi)}]"
            macros[f"k{key}{mk}"] = str(k)
            macros[f"above{key}{mk}"] = num(float(r["above_chance"]))
            if r["extra_metric"]:
                macros[f"extra{key}{mk}"] = pct(float(r["extra_value"])) + r"\%"
            cell.append(rf"{pct(k / n)}\% {{\scriptsize[{pct(lo)}; {pct(hi)}]}}")
        macros[f"n{key}"] = first["n"]
        macros[f"chance{key}"] = pct(float(first["chance"])) + r"\%"
        macros[f"p{key}"] = num(float(first["mcnemar_p"]), 3)
        base = "---"
        if first["baseline_accuracy"] not in ("", "nan"):
            n = int(first["n"])
            kb = round(float(first["baseline_accuracy"]) * n)
            macros[f"base{key}"] = pct(kb / n) + r"\%"
            base = rf"{pct(kb / n)}\% ({tex(first['baseline'].replace(' (treinado)', ''))})"
        body.append(rf"{tex(label)} & {first['n']} & {pct(float(first['chance']))}\% & {cell[0]} & {cell[1]} & "
                    rf"{base} & {num(float(first['mcnemar_p']), 3)} \\")
    lines = [r"\begin{table}[htbp]", r"\centering\footnotesize",
             r"\caption{Benchmark: acurácia dos dois VLMs (zero-shot) por tarefa, com o intervalo de Wilson de 95\% "
             r"entre colchetes, o acaso, o baseline clássico treinado e o valor-p do teste de McNemar (8B $\times$ 4B). "
             r"Fonte: \texttt{results/06\_benchmark\_summary.csv}.}",
             r"\label{tab:benchmark}",
             r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}X r r l l l r}",
             r"\toprule",
             r"\textbf{Tarefa} & \textbf{n} & \textbf{Acaso} & \textbf{Qwen3-VL-8B} & \textbf{Qwen3-VL-4B} & "
             r"\textbf{Baseline} & \textbf{p} \\", r"\midrule", *body, r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (OUT_TAB / "benchmark.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_cost(macros):
    rows = read_csv("06_cost_summary.csv")
    rows.sort(key=lambda r: (r["notebook"], r["model"] != "qwen3-vl-8b"))
    body = []
    for r in rows:
        gpu = r["gpu"].replace("NVIDIA ", "").replace("-SXM4-40GB", "")
        body.append(rf"{r['notebook']} & {tex(r['tarefa'])} & {gpu} & {tex(r['model'])} & "
                    rf"{num(r['seconds_median'])} & {num(r['weights_gb'], 1)} & {num(r['razao_tempo_4b_8b'])} \\")
        mk = MODEL_KEY[r["model"]]
        macros[f"seg{mk}NB{chr(64 + int(r['notebook']))}"] = num(r["seconds_median"])  # NBB=02, NBC=03, ...
        macros[f"pesos{mk}"] = num(r["weights_gb"], 1)
        macros[f"razaoNB{chr(64 + int(r['notebook']))}"] = num(r["razao_tempo_4b_8b"])
    lines = [r"\begin{table}[htbp]", r"\centering\footnotesize",
             r"\caption{Custo de inferência por notebook: tempo mediano por imagem (sem a chamada de aquecimento), "
             r"memória dos pesos e razão de tempo 4B/8B (comparável só dentro do mesmo notebook, com a mesma GPU e o "
             r"mesmo prompt). Fonte: \texttt{results/06\_cost\_summary.csv}.}",
             r"\label{tab:custo}",
             r"\begin{tabularx}{\textwidth}{c >{\raggedright\arraybackslash}X l l r r r}",
             r"\toprule",
             r"\textbf{NB} & \textbf{Tarefa} & \textbf{GPU} & \textbf{Modelo} & \textbf{s/imagem} & "
             r"\textbf{Pesos (GB)} & \textbf{4B/8B} \\", r"\midrule", *body, r"\bottomrule", r"\end{tabularx}",
             r"\end{table}"]
    (OUT_TAB / "custo.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_TAB.mkdir(exist_ok=True)
    OUT_FIG.mkdir(exist_ok=True)
    macros = {}
    total = build_history()
    macros["horasTotal"] = str(total)
    build_benchmark(macros)
    build_cost(macros)
    lines = ["% Gerado por gerar_tabelas.py a partir de results/ e docs/cronograma.md. Não editar à mão."]
    for k, v in sorted(macros.items()):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (OUT_TAB / "numeros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for f in FIGURES_USED:
        shutil.copy2(FIGS / f, OUT_FIG / f)
    print(f"histórico: {total} h | macros: {len(macros)} | figuras copiadas: {len(FIGURES_USED)}")


if __name__ == "__main__":
    main()
