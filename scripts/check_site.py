"""Проверка собранного сайта (_site) после quarto render.

    python scripts/check_site.py

Ищет: формулы, которые не распознались (остатки $ и \\frac в тексте),
страницы без заголовка (<title> из имени временного файла), ошибки
исполнения ячеек (Traceback в выводе), лекции без ноутбука .ipynb (или
ноутбук с выводами). Код возврата 1, если что-то найдено.
"""
import glob
import os
import html
import json
import re
import sys

problems = []
for f in sorted(glob.glob("_site/**/*.html", recursive=True)):
    s = open(f, encoding="utf-8").read()
    title = re.search(r"<title>([^<]*)</title>", s)
    if not title or "quarto-input" in title.group(1):
        problems.append(f"{f}: нет заголовка страницы")
    if re.search(r"Traceback \(most recent call last\)|Error</span>:", s):
        problems.append(f"{f}: в выводе ячейки ошибка (Traceback)")
    t = re.sub(r'<span class="math[^"]*">.*?</span>', "", s, flags=re.S)
    t = re.sub(r"<(script|style|code|pre)[^>]*>.*?</\1>", "", t, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    for m in re.finditer(r".{0,40}(?:\$|\\(?:frac|lvert|rangle|mathrm|sqrt)\b).{0,40}", t):
        problems.append(f"{f}: нераспознанная формула: …{m.group(0).strip()}…")

for f in sorted(glob.glob("_site/Лекции/Часть_*/*/лекция.html") + glob.glob("_site/Лабораторные/*/лабораторная.html")):
    nb_path = f[:-len(".html")] + ".ipynb"
    try:
        nb = json.load(open(nb_path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"{nb_path}: нет ноутбука или он не читается ({e})")
        continue
    if any(c.get("outputs") for c in nb.get("cells", [])):
        problems.append(f"{nb_path}: в ноутбуке есть выводы ячеек")
    if "path" in nb.get("metadata", {}).get("kernelspec", {}):
        problems.append(f"{nb_path}: в метаданных ядра остался локальный путь")

# в публичный сайт не должно попасть ничего из эталонных решений
for f in glob.glob("_site/**/*", recursive=True):
    if "Лабораторные_решения" in f or os.path.basename(f).startswith("решение"):
        problems.append(f"{f}: файл эталонного решения на сайте")
for f in glob.glob("_site/Лабораторные/**/*.*", recursive=True):
    if f.endswith((".html", ".ipynb", ".qmd")):
        s_ = open(f, encoding="utf-8").read()
        if "# РЕШЕНИЕ" in s_ or "КОНЕЦ РЕШЕНИЯ" in s_ or "{.решение}" in s_ or 'class="решение' in s_:
            problems.append(f"{f}: в заготовке остался фрагмент решения")

print("\n".join(problems) if problems else "сайт: замечаний нет")
sys.exit(1 if problems else 0)
