## О работе

Система состоит из трёх компонентов:

1. **LLM-декомпозиция** — пользовательский запрос раскладывается на структурированные подзапросы (позитивные и негативные) языковой моделью
2. **Retrieval** — кандидатные POI отбираются через Personalized PageRank над гибридным семантико-пространственным графом
3. **Ordering** — отобранные POI упорядочиваются через решение задачи ориентирования (Orienteering Problem) с жёстким бюджетом по расстоянию через эвристический солвер LKH-3

## Главные результаты

Сравнение пяти методов на полной тестовой выборке (3 321 запрос, 178 городов):

| Метод | F1 | Completion |
|---|---|---|
| M1 — cossim baseline | 0,147 | 100% |
| M2 — ITINERA (SOTA baseline) | 0,147 | 51% |
| M3 — PPR + CSO* | 0,132 | 100% |
| M4 — ITINERA retrieval + OP | 0,165 | 100% |
| **M5 — PPR + OP (предлагаемая система)*** | **0,182** | **100%** |

\* PPR с оптимальными параметрами по grid search на val: `τ=0.1, α=0.3, λ=1.0`.

Предлагаемая система достигает прироста F1 на +24% относительно baseline ITINERA при 100% completion rate против 51% у ITINERA на сложных запросах в плотных городах.


## Структура репозитория

```
src/ttdp/
  decomp/                 кэш LLM-декомпозиций запросов
  eval/                   метрики оценки (RR, Prec, F1, AM, OL, compliance, utilization)
  itinera/                адаптированный pipeline ITINERA (baseline M2)
  llm/                    эмбеддинги (rubert-mini-frida) и клиент OpenRouter
  methods/                реализации методов M1-M5
    cossim_baseline.py        M1
    itinera_method.py         M2
    itinera_op.py             M4 (ITINERA retrieval + OP)
    ppr_cso.py                M3 (PPR + CSO)
    ppr_op.py                 M5 (полная предлагаемая система)
  op_solver/              обёртка над LKH-3
  ppr/                    компоненты PPR retrieval
    graph.py                  построение гибридного графа POI
    retrieval.py              power iteration PPR
    seeds.py                  построение seed-вектора из декомпозированного запроса

scripts/
  build_splits.py                       построение val/test разбиения
  precompute_decompositions.py          батч LLM-декомпозиций запросов
  precompute_subquery_embeddings.py     эмбеддинги подзапросов
  ppr_grid_search.py                    grid search PPR на val (4 города)
  retrieval_final_test.py               сравнение PPR vs ITINERA retrieval на full test
  eval_final.py                         главная оценка M1-M5
  rerun_ppr_best.py                     перезапуск M3/M5 с оптимальными параметрами PPR
  report_grid_search.py                 печать результатов grid search
  report_retrieval_test.py              печать результатов retrieval comparison
```

## Воспроизведение результатов

Корпус данных (POI, маршруты, запросы) не включён в репозиторий из-за объёма. Процедура построения корпуса описана в Главе «Метод», Раздел 4 диссертации.

При наличии данных в `data/` (см. ожидаемую схему ниже) воспроизведение проходит в следующем порядке:

```bash
# 1. Установка
pip install -e .

# 2. Сборка LKH-3
cd external/LKH-3.0.14 && make && cd ../..

# 3. API-ключ OpenRouter для LLM-декомпозиции
export OPENROUTER_API_KEY="..."

# 4. Предвычисление декомпозиций и эмбеддингов (один раз)
python scripts/precompute_decompositions.py
python scripts/precompute_subquery_embeddings.py

# 5. Построение разбиений
python scripts/build_splits.py

# 6. Grid search PPR на валидации
python scripts/ppr_grid_search.py
python scripts/report_grid_search.py

# 7. Сравнение retrieval (PPR vs ITINERA) на full test
python scripts/retrieval_final_test.py
python scripts/report_retrieval_test.py

# 8. Главная оценка M1-M5
python scripts/eval_final.py

# 9. Перезапуск M3 и M5 с лучшими параметрами PPR
python scripts/rerun_ppr_best.py M5
python scripts/rerun_ppr_best.py M3
```

## Ожидаемая структура данных

```
data/
  cities/                  каталоги POI по городам ({city_id}_ru.csv, {city_id}_ru.npy)
  pois.csv                 единый каталог POI (после дедупликации)
  routes_gt.csv            эталонные маршруты с POI ids
  queries.csv              пользовательские запросы (query_id, route_id, city_id, condition, difficulty)
  city_bboxes.jsonl        bounding boxes городов
  splits.json              val/test разбиение
  decompositions.parquet   кэш LLM-декомпозиций запросов
  query_embeddings.npy     эмбеддинги запросов
  subquery_embeddings.npy  эмбеддинги подзапросов
  subquery_vocab.json      словарь {текст_подзапроса → индекс в subquery_embeddings.npy}, дедуплицированный
```

## Зависимости

Python 3.12+. Основные библиотеки указаны в `pyproject.toml`: numpy, scipy, pandas, scikit-learn, networkx, shapely, transformers, openai, tqdm, pyarrow, optuna.

Внешние зависимости:
- LKH-3.0.14 (включён в `external/`, требует компиляции через `make`)
- OpenRouter API (для LLM-декомпозиции запросов через Claude Haiku 4.5)
