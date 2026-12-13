# R5 · Лучший результат на Stepik

**NDCG@10 — 0,30649753 на 10 466 выдачах.** Для отправки скопируйте [submission-top10.txt](submission-top10.txt) целиком, включая заголовок. В [submission.csv](submission.csv) сохранены оценки всех 979 632 пар запроса и объявления.

[Сборка](build.py) берёт [прогноз R4](../experiments/round4/submission.csv), добавляет оценки сети внимания и символьной модели, затем сортирует объявления внутри каждой выдачи. [Формула ансамбля](../avito_rank/ensemble.py) и [сравнение вариантов R5](../experiments/round5/README.md).

## Пересборка

Запускайте из корня проекта в окружении Python 3.9 с зависимостями из [requirements.txt](../requirements.txt). Для каждого запуска укажите новый каталог.

```bash
VECLIB_MAXIMUM_THREADS=1 python -m solution --rebuild --output outputs/r5
python scripts/verify_packages.py --compare-r5 outputs/r5
```

Первая команда использует сохранённый R4 и [конфигурацию гибрида](../experiments/hybrid/frozen.json). Вторая сравнивает CSV и TXT с файлами этой папки побайтно. [Как обучить предыдущие модели и проверить готовые пакеты](../docs/reproduce.md).
