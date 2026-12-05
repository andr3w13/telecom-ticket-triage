"""Generate P1 notebooks with nbformat (run: python notebooks/build_p1_notebooks.py).

* notebooks/00_p1_eda.ipynb           - plots from reports/figures/eda_*.csv (+ optional fresh EDA run)
* notebooks/01_p1_llm_labeling.ipynb  - silver labeling in Colab (T4)
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/andr3w13/telecom-ticket-triage"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def _colab_setup(extra_pip: str) -> list:
    return [
        code(
            "# Ветка репозитория, из которой берём код и data/processed/unlabeled_sample.jsonl\n"
            'BRANCH = "main"\n'
            f'REPO_URL = "{REPO_URL}"\n'
            "import os, subprocess\n"
            'if not os.path.exists("/content/telecom-ticket-triage"):\n'
            '    subprocess.run(["git", "clone", REPO_URL, "/content/telecom-ticket-triage"], check=True)\n'
            '%cd /content/telecom-ticket-triage\n'
            '!git fetch -q origin && git checkout -q $BRANCH && git pull -q origin $BRANCH\n'
            "!git log --oneline -1"
        ),
        code(
            "# Пакет проекта (editable) и только недостающие зависимости\n"
            "!pip install -q -e .\n"
            'import os, sys; sys.path.insert(0, os.path.abspath("src"))  # пакет виден без перезапуска среды\n'
            f"{extra_pip}"
        ),
        code(
            "# HF_TOKEN из секретов Colab (значок ключа слева). Модель открытая, токен ускоряет скачивание.\n"
            "try:\n"
            "    from google.colab import userdata\n"
            '    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN") or ""\n'
            "except Exception as e:\n"
            '    print("HF_TOKEN не найден, продолжаем без него:", e)'
        ),
        code(
            "# Google Drive: здесь живут кеш (resume) и итоговые артефакты\n"
            "from google.colab import drive\n"
            'drive.mount("/content/drive")\n'
            'DRIVE_DIR = "/content/drive/MyDrive/telecom-triage/labeling"\n'
            "os.makedirs(DRIVE_DIR, exist_ok=True)\n"
            'CACHE_PATH = f"{DRIVE_DIR}/llm_labels_cache.jsonl"\n'
            "# 4-bit копия модели на Drive (~5.5 GB): первый запуск сохраняет её, следующие грузят отсюда, без скачивания 15 GB\n"
            'os.environ["TRIAGE_LABELING_MODEL_DIR"] = "/content/drive/MyDrive/telecom-triage/models/qwen2.5-7b-instruct-bnb4"\n'
            "print(CACHE_PATH)"
        ),
    ]


def labeling_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# 01 · P1 · LLM-разметка silver (Colab, T4)\n\n"
            "Что делает ноутбук: размечает открытой LLM (`Qwen/Qwen2.5-7B-Instruct`, 4-bit) все ~4500 реплик из "
            "`data/processed/unlabeled_sample.jsonl` — и silver (train/val), и 600 gold-кандидатов "
            "(их LLM-метки нужны, чтобы предзаполнить листы разметки и посчитать согласие LLM с людьми).\n\n"
            "Для каждой реплики модель возвращает JSON: `intent`, `sub_intent`, `sentiment`, `urgency`, "
            "`entities` (`{text, label}`); char-спаны сущностей считает код (`triage.labeling.parse`).\n\n"
            "**Как запускать:** Runtime → Change runtime type → **T4 GPU**, затем Run all. "
            "Сначала идёт smoke-тест на 16 примерах, потом полный прогон.\n\n"
            "**Время:** backend `transformers` (по умолчанию, надёжный) — примерно 2.5–3.5 ч на T4; "
            "backend `vllm` (AWQ + guided JSON + prefix caching) — примерно 40–60 мин, но установка vLLM в Colab "
            "иногда ломается, тогда возвращайтесь к `transformers`.\n\n"
            "**Если сессия оборвалась:** просто запустите ноутбук заново — ответы кешируются на Google Drive "
            "(`MyDrive/telecom-triage/labeling/llm_labels_cache.jsonl`) и повторно не считаются.\n\n"
            "**Результат:** `silver_labeled.jsonl` + `llm_labels_cache.jsonl` в zip-архиве "
            "`p1_silver_labels.zip` (скачивается в конце и лежит на Drive). Передать интегратору → "
            "положить в `data/processed/silver_labeled.jsonl`."
        ),
        code("!nvidia-smi\nimport torch\nassert torch.cuda.is_available(), 'Нужен GPU: Runtime -> Change runtime type -> T4 GPU'\nprint(torch.cuda.get_device_name(0))"),
        *_colab_setup(
            "# transformers / accelerate / torch уже есть в Colab; bitsandbytes нужен для 4-bit\n"
            "!pip install -q bitsandbytes\n"
            "# Для быстрого backend раскомментируйте (ставит свой torch, 3-5 минут):\n"
            "# !pip install -q vllm"
        ),
        code(
            '# Параметры запуска\nBACKEND = "transformers"   # или "vllm" / "auto" (vllm, а если не вышло - transformers)\n'
            "SMOKE_LIMIT = 16\n"
            "from triage.utils import load_config\n"
            'cfg = load_config("labeling"); cfg'
        ),
        md("## Smoke-тест на нескольких примерах\nПроверяем, что модель грузится и отвечает валидным JSON."),
        code(
            "from triage.labeling.llm_label import run_label\n"
            "from triage.data.io import read_jsonl\n"
            'smoke = run_label(limit=SMOKE_LIMIT, cache_path=CACHE_PATH, backend=BACKEND,\n'
            '                  output_path="data/processed/silver_smoke.jsonl")\n'
            "for r in read_jsonl(smoke)[:5]:\n"
            '    print(r["text"][:120]); print("  ->", r["intent"], r["sub_intent"], r["sentiment"], r["urgency"],\n'
            '          [(e["label"], e["text"]) for e in r["entities"]])'
        ),
        md("## Полный прогон (~4500 реплик)\nПрогресс и ETA печатаются каждые 10 батчей. Можно прерывать и перезапускать."),
        code('out = run_label(cache_path=CACHE_PATH, backend=BACKEND)\nout'),
        md("## Проверка результата"),
        code(
            "import pandas as pd, json\n"
            "df = pd.DataFrame(read_jsonl(out))\n"
            "print(len(df), 'rows;', df.pool.value_counts().to_dict())\n"
            "print(df.intent.value_counts())\n"
            "print(df.sentiment.value_counts(normalize=True).round(3))\n"
            "print(df.urgency.value_counts(normalize=True).round(3))\n"
            "print('mean entities per turn:', df.entities.map(len).mean().round(2))\n"
            "print('agreement with keyword pre-label:', (df.intent == df.pre_label).mean().round(3))\n"
            "cache = [json.loads(l) for l in open(CACHE_PATH, encoding='utf-8') if l.strip()]\n"
            "print('invalid answers:', sum(not c['valid'] for c in cache))"
        ),
        md("## Сохранение: Drive + zip для скачивания"),
        code(
            "import shutil, zipfile\n"
            'shutil.copy(out, f"{DRIVE_DIR}/silver_labeled.jsonl")\n'
            'zip_path = "/content/p1_silver_labels.zip"\n'
            'with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:\n'
            '    z.write(out, "silver_labeled.jsonl")\n'
            '    z.write(CACHE_PATH, "llm_labels_cache.jsonl")\n'
            'shutil.copy(zip_path, f"{DRIVE_DIR}/p1_silver_labels.zip")\n'
            "from google.colab import files\n"
            "files.download(zip_path)"
        ),
    ]
    nb.metadata.update({"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                        "kernelspec": {"name": "python3", "display_name": "Python 3"},
                        "language_info": {"name": "python"}})
    return nb


def eda_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# 00 · P1 · EDA: графики\n\n"
            "Таблицы считает `python -m triage.cli eda` (или `python -m triage.data.eda`) локально и кладёт в "
            "`reports/figures/eda_*.csv` + `eda_summary.json`. Этот ноутбук только рисует по ним графики "
            "`reports/figures/eda_*.png` (нужен matplotlib: есть в Colab). Выводы — в `docs/eda.md`.\n\n"
            "В Colab: раскомментируйте первую ячейку (клон репозитория)."
        ),
        code(
            "# В Colab:\n"
            f"# !git clone -q {REPO_URL} /content/telecom-ticket-triage\n"
            "# %cd /content/telecom-ticket-triage\n"
            "import json, os\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
            "FIG = Path('reports/figures') if Path('reports/figures').exists() else Path('../reports/figures')\n"
            "summary = json.loads((FIG / 'eda_summary.json').read_text(encoding='utf-8'))\n"
            "summary['corpus']['n_conversations'], summary['corpus']['n_rows']"
        ),
        code(
            "def save(name):\n    plt.tight_layout(); plt.savefig(FIG / f'eda_{name}.png', dpi=120); plt.show()\n\n"
            "t = pd.read_csv(FIG / 'eda_turns_per_conversation.csv', index_col=0)\n"
            "t[t.index <= 45].plot.bar(legend=False, figsize=(10, 3), color='#4C78A8', width=0.9)\n"
            "plt.title('Реплик в диалоге (выборка 20k диалогов)'); plt.xlabel('реплик'); plt.ylabel('диалогов')\n"
            "save('turns_per_conversation')"
        ),
        code(
            "w = pd.read_csv(FIG / 'eda_client_words_hist.csv', index_col=0)\n"
            "w.plot.bar(legend=False, figsize=(10, 3), color='#4C78A8', width=0.9)\n"
            "plt.title('Длина реплики клиента, слов (80 = 80+)'); plt.xlabel('слов'); plt.xticks(range(0, 81, 10), range(0, 81, 10))\n"
            "save('client_words')"
        ),
        code(
            "c = pd.read_csv(FIG / 'eda_turn_categories.csv', index_col=0)\n"
            "c['share'].sort_values().plot.barh(figsize=(7, 3), color='#4C78A8')\n"
            "plt.title('Категории реплик клиента (фильтр информативности)'); plt.xlabel('доля')\n"
            "save('turn_categories')"
        ),
        code(
            "p = pd.read_csv(FIG / 'eda_prelabel_intents.csv', index_col=0)\n"
            "p['first_turn_share'].sort_values().plot.barh(figsize=(7, 5), color='#4C78A8')\n"
            "plt.title('Темы диалогов по keyword-предразметке (первая информативная реплика)'); plt.xlabel('доля диалогов')\n"
            "save('prelabel_intents')"
        ),
        code(
            "b = pd.read_csv(FIG / 'eda_client_bigrams.csv').head(25)\n"
            "b.set_index('ngram')['count'].sort_values().plot.barh(figsize=(7, 7), color='#4C78A8')\n"
            "plt.title('Частые биграммы в информативных репликах клиента')\n"
            "save('client_bigrams')"
        ),
    ]
    nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
    return nb


def main() -> None:
    for name, nb in [("00_p1_eda.ipynb", eda_notebook()), ("01_p1_llm_labeling.ipynb", labeling_notebook())]:
        nbf.validate(nb)
        path = HERE / name
        nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
