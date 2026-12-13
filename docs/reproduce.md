# Воспроизведение и проверка

[Обзор](../README.md) · [Журнал исследования](research.md) · [Две выдачи с ручным расчётом NDCG](ranking-examples.md)

Скопируйте исходные файлы задания в `data/` без распаковки. Для проверки пакетов нужен `test.csv.gz`, для обучения также понадобится `train.csv.gz`. Для обучения гибрида с нуля скопируйте в ту же папку шаблон `sample_submission.csv`. По нему проверяются ключи тестовых пар.

Все команды запускаются из корня проекта. Для пересборки и исследования используется Python 3.9 и [зафиксированные версии библиотек](../requirements.txt). На macOS для LightGBM может понадобиться OpenMP (`brew install libomp`).

## 1. Проверить готовый пакет

**Вход.** `data/test.csv.gz`, упаковщик `data/pack_submission.py` и по одному CSV и TXT в `experiments/hybrid/final`, `experiments/round4` и `solution`. Достаточно NumPy и pandas.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.3.1
python scripts/verify_packages.py
```

**Результат.** Скрипт проверяет полноту и уникальность 979 632 пар, конечность скоров и порядок при равенстве. Он пересобирает TXT во временном каталоге и сравнивает его с сохранённым файлом побайтно. В терминале ожидаются `experiments/hybrid/final: OK`, `experiments/round4: OK` и `solution: OK`. Stepik рассчитывает NDCG на закрытых метках.

Для отправки скопируйте всё содержимое [пакета R5](../solution/submission-top10.txt), включая заголовок.

## 2. Пересобрать R5

**Вход.** `data/train.csv.gz`, `data/test.csv.gz`, `data/pack_submission.py`, рецепт `experiments/hybrid/frozen.json` и сохранённый `experiments/round4/submission.csv`. R5 использует R4 как готовую оценку для каждой тестовой пары. При сборке строки R4 сопоставляются с оценками Attention и символьной сети по `search_id, item_id`. Для другого CSV R4 укажите `--r4-csv ПУТЬ`.

В активном окружении Python 3.9 выполните команды ниже. Понадобится несколько гигабайт места под временные признаки.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OUT=$(mktemp -d)
VECLIB_MAXIMUM_THREADS=1 python -m solution --rebuild --output "$OUT/r5"
python scripts/verify_packages.py --compare-r5 "$OUT/r5"
```

Последняя команда сравнивает оба файла с сохранённой R5 побайтно и выводит SHA-256. При первом несовпадении проверка завершится с ошибкой.

Команда пересборки готовит признаки, обучает гибрид и сеть внимания на дне 0 и рассчитывает их оценки на дне 2. На этих оценках обучается символьная поправка за одну эпоху с seed 42. Контрольная сеть Attention с seed 42 обучается на днях 0–4. Её тестовый прогноз и символьная поправка смешиваются с оценкой R4 и передаются упаковщику. Это все этапы, нужные для готового R5.

**Результат.** В `$OUT/r5/` появятся `submission.csv` и `submission-top10.txt`. Временные признаки удаляются по завершении команды. При другом оборудовании или версиях библиотек скоры и порядок равных или близких кандидатов могут отличаться.

<details>
<summary>Как получить CSV R4 при пересчёте предыдущих раундов</summary>

При наличии `experiments/hybrid/final/submission.csv` команда R4 использует этот прогноз. Чтобы переобучить гибрид, сначала запустите `experiments.code.submit` и передайте полученный CSV аргументом `--hybrid-csv` в R4.

```bash
export VECLIB_MAXIMUM_THREADS=1
PREVIOUS=$(mktemp -d)
python -m experiments.code.submit --recipe experiments/hybrid/frozen.json \
  --data-dir data --output-dir "$PREVIOUS/hybrid"
python -m experiments.code.round4 --hybrid-csv "$PREVIOUS/hybrid/submission.csv" \
  --output "$PREVIOUS/r4"
python -m solution --rebuild --r4-csv "$PREVIOUS/r4/submission.csv" \
  --output "$PREVIOUS/r5"
```

R4 сохраняет `results.csv`, `long_gap.csv`, `submission.csv` и `submission-top10.txt` в `$PREVIOUS/r4/`. Локальные метрики и условия запуска приведены в [отчёте R4](../experiments/round4/README.md).

</details>

## 3. Повторить исследование

**Вход.** `data/train.csv.gz`, рецепт `experiments/hybrid/frozen.json` и зависимости обучения. Проверки E5 и BGE-M3 дополнительно требуют локальных весов и токенизаторов.

```bash
python scripts/baselines.py
```

Скрипт печатает три ориентира. На дне 4 для 6 397 выдач ожидаются NDCG@10 **0,177134** для случайной перестановки, **0,263564** для `pctr` и **0,271608** для сортировки по словам запроса и `pctr`.

[Команды экспериментов R5](../experiments/round5/README.md#воспроизведение) переобучают валидационные модели, проверяют альтернативные функции потерь и способы отбора отрицательных примеров. В новый каталог выводятся `results.csv`, разбор выдач и, при запуске обеих языковых моделей, `sample.csv`. Эти проверки можно запускать независимо от пересборки пакета.

### Графики

```bash
python -m pip install matplotlib==3.9.4
python scripts/figures.py
```

Скрипт обновляет PNG в `docs/figures/` по [сводке метрик](history.csv), [позициям объявлений](../experiments/round4/diagnostics.md) и [результатам R5](../experiments/round5/results.csv). Модели при этом не обучаются.

## Контрольные суммы сохранённых файлов

Для сравнения можно использовать `shasum -a 256 experiments/round4/submission-top10.txt`. Эти SHA-256 относятся к конкретным файлам в проекте.

| Путь от корня | SHA-256 |
|---|---|
| `experiments/hybrid/final/submission-top10.txt` | `cf4ac646e8836a9505cc58892ac45e3692943e3843ecc5f2c57955cab3b470ab` |
| `experiments/hybrid/final/submission.csv` | `cda45bec34ae819b13f03449c8ed67151793ab9ab9d31a38d8b25f6fd50c68d4` |
| `experiments/round4/submission-top10.txt` | `2c6a8fa75788d5f03c76ceb3b8af4d9d623cea031be4344840c12344bf743c61` |
| `experiments/round4/submission.csv` | `783df219b149fb4ab633485576cb6e2ddf582bc387a709ff7e81311ce306e2db` |
| `solution/submission-top10.txt` | `7eea87a681ef8e9aecb56db5a623d9fed561013eaa345afe0e2abcb2cb489ca5` |
| `solution/submission.csv` | `0b6ad203850a563a2d28304804add3ef19d2db9ba7476210da9bac8fdebea2ac` |


## Проверка изменений в коде

Из корня проекта в активном окружении выполните команды ниже.

```bash
python -m pip install -r requirements-dev.txt
ruff check
ruff format --check
python -m unittest discover -s tests -v
```

Настройки Ruff находятся в [pyproject.toml](../pyproject.toml). Проверка охватывает пакет, скрипты и тесты. Упаковщик организаторов в `data/` оставлен без изменений.
