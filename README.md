# Ранжирование объявлений в поиске Avito

Для каждой поисковой выдачи нужно расположить объявления так, чтобы открытия и контакты чаще попадали в первые десять позиций. На Stepik ансамбль R5 с символьной поправкой получил **0,30649753 NDCG@10** на 10 466 выдачах.

[Лучшее решение R5](solution/README.md) · [Эксперименты](experiments/README.md)

[Готовый пакет для Stepik](solution/submission-top10.txt) · [Проверка и пересборка](docs/reproduce.md) · [Две выдачи с ручным расчётом NDCG](docs/ranking-examples.md)

## Как обучить модели и получить прогноз

Скопируйте `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` из задания Stepik в [data/](data/README.md). Архивы распаковывать не нужно. Запустите команды из корня проекта в Bash или Zsh с Python 3.9. На macOS для LightGBM может понадобиться `brew install libomp`.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.code.submit --recipe experiments/hybrid/frozen.json --data-dir data --output-dir "$OUT/hybrid"
python -m experiments.code.round4 --hybrid-csv "$OUT/hybrid/submission.csv" --output "$OUT/r4"
python -m solution --rebuild --r4-csv "$OUT/r4/submission.csv" --output "$OUT/r5"
echo "$OUT/r5"
```

В последней папке появятся `submission.csv` со скорами и `submission-top10.txt` для Stepik. Сохраните их из временной папки, если они понадобятся позже.

[Обучение гибрида](experiments/code/submit.py) → [обучение R4](experiments/code/round4.py) → [сборка R5](solution/build.py) → [запись CSV и упаковка](avito_rank/submission.py).

Для проверки готового решения без обучения достаточно `data/test.csv.gz`, NumPy и pandas. Команда `python scripts/verify_packages.py` заново соберёт пакеты из сохранённых CSV и сравнит их с TXT. [Ускоренный запуск с готовым R4 и сравнение прогнозов](docs/reproduce.md).

## Результаты

| Модель | День 4, локально | Stepik | Что изменилось |
|---|---:|---:|---|
| [R2](experiments/improved/REPORT.md) | 0,297375 | 0,29559992 | Два LightGBM с разными целями |
| [R3](experiments/semantic-contact/REPORT.md) | 0,298046 | 0,29476546 | Отдельные прогнозы открытий и контактов |
| [Гибрид](experiments/hybrid/frozen.json) | 0,303649 | 0,30110298 | CatBoost, полносвязные сети и признаки конкурентов |
| [R4 — гибрид с вниманием](experiments/round4/README.md) | 0,307549 | 0,30608810 | Смесь гибрида и сети внимания поровну, поправка по словам с весом 0,25 |
| [R5 — ансамбль с символьной поправкой](experiments/round5/README.md) | **0,309066** | **0,30649753** | Увеличен вес Attention с seed 42, добавлена символьная сеть |

По сравнению с R4 прирост составил +0,001517 на дне 4 и +0,00040943 на Stepik. День 4 многократно использовался при выборе из 41 варианта. Сравнение исследовательское, а бутстрэп для фиксированных прогнозов описывает только разброс по выдачам. [Журнал исследования](docs/research.md)

## Как R5 сортирует одну выдачу

```mermaid
flowchart LR
    A["Запрос и объявления"] --> B["R4 · прогноз из CSV"]
    A --> C["Attention · seed 42"]
    A --> D["Символьная поправка · 1 эпоха"]
    B -->|"× 0,8"| E["Скор R5"]
    C -->|"× 0,2"| E
    D -->|"× 0,5"| E
    E --> F["Сортировка и первые 10 позиций"]
```

```python
score_r5 = 0.8 * score_r4 + 0.2 * attention_seed42 + 0.5 * char_correction
```

Attention с seed 42 уже входит в R4. Дополнительное слагаемое увеличивает её вклад. Символьная сеть оценивает совместимость запроса и заголовка по фрагментам из 3–4 символов. Её выход с весом 0,5 прибавляется к скору для сортировки, поэтому сумма коэффициентов может превышать единицу. Коэффициенты выбраны по локальным сравнениям, их оптимальность не установлена. [Сборка R5](solution/build.py)

NDCG@10 учитывает выдачи с действиями. Вес открытия без контакта равен 1, вес контакта — 3. На позиции `i` в первой десятке вклад равен `target / log₂(i + 1)`. Сумму делят на DCG при идеальном порядке. При равном скоре выше ставится лексикографически меньший `item_id`. [Поля данных](data/README.md) · [Реализация метрики](avito_rank/metrics.py)

## Навигация

| Задача | Куда смотреть |
|---|---|
| Прогноз и упаковка | [Сборка R5](solution/build.py), [формулы ансамблей](avito_rank/ensemble.py), [сеть внимания](avito_rank/models/attention.py), [упаковщик Stepik](data/pack_submission.py) |
| Модели и данные | [Признаки](avito_rank/features), [модели](avito_rank/models), [метрики](avito_rank/metrics.py) |
| Проверка гипотез | [Код экспериментов](experiments/code), [Журнал исследования](docs/research.md), [отчёт R4](experiments/round4/README.md), [варианты и команды R5](experiments/round5/README.md) |
| Исходные данные и проверка кода | [Словарь полей](data/README.md), [тесты](tests) |
