"""Очистка ноутбуков лекций и заготовок лабораторных после сборки сайта (post-render в _quarto.yml).

Ноутбуки (_site/Лекции/**/лекция.ipynb) собираются без выполнения ячеек:
студент запускает их сам, а вывод ячеек показан на странице лекции.
Скрипт убирает из метаданных путь к ядру на машине сборки, гарантирует
пустые выводы и проверяет ноутбук схемой nbformat.
"""
import glob
import json
import os

import nbformat

ROOT = os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_site")
KERNEL = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}

count = 0
PATTERNS = [os.path.join(ROOT, "Лекции", "**", "лекция.ipynb"),
            os.path.join(ROOT, "Лабораторные", "*", "лабораторная.ipynb")]
for path in sorted(p for pat in PATTERNS for p in glob.glob(pat, recursive=True)):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    nb.setdefault("metadata", {})["kernelspec"] = dict(KERNEL)
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    nbformat.validate(nbformat.from_dict(nb))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    count += 1
print(f"ноутбуки лекций и заготовки лабораторных: {count} очищено и проверено")
