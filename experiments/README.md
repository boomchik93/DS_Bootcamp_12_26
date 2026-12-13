# Эксперименты

[Лучший пакет R5](../solution/README.md) · [Журнал исследования](../docs/research.md) · [Метрики по дням](../docs/history.csv)

В ранних отчётах выбор модели отражает результаты на момент эксперимента. Например, R3 обошёл R2 на дне 4, но уступил ему на Stepik.

| Этап | Что проверяли | Материалы |
|---|---|---|
| Ориентиры и R1 | pCTR, совпадение слов и первый ранжировщик | [Базовые оценки](baselines/results.json), [отчёт](model-selection/REPORT.md), [прогноз](model-selection/final/) |
| R2 | Ансамбль двух LightGBM | [Отчёт](improved/REPORT.md), [прогноз](improved/final/), [сравнение архитектур](architecture/REPORT.md) |
| R3 | Раздельный прогноз действий, контекст и групповые цели | [Отчёт](semantic-contact/REPORT.md), [контекст](semantic-contact/context/), [групповые цели](semantic-contact/listwise/) |
| Гибрид | CatBoost, нейросети и признаки конкурентов | [Конфигурация](hybrid/frozen.json), [прогноз](hybrid/final/), [повторное ранжирование](rerank/REPORT.md) |
| R4 | Сеть внимания и поправка по словам | [Отчёт](round4/README.md), [разбор ошибок](round4/diagnostics.md) |
| Подбор R5 | Веса ансамбля, функции потерь и символьная сеть | [Отчёт](round5/README.md), [результаты](round5/results.csv) |

В [code/](code/) находятся скрипты экспериментов. Общие модели и признаки лежат в [avito_rank/](../avito_rank/). Для пересборки R5 нужны файлы `hybrid/frozen.json` и `round4/submission.csv`. Новые результаты сохраняйте в `outputs/`, чтобы не перезаписать контрольные прогнозы.
