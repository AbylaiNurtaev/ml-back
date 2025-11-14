
# Проект: Semantic Job Title Classification

Проект представляет собой полноценный пайплайн:

- обучение модели классификации профессий по тексту вакансии/требований;
- API-сервис на FastAPI;
- простой веб-интерфейс для работодателя (ввод текста → предсказанная профессия).

Модель использует **sentence-transformers** (эмбеддинги текста), поэтому умеет лучше
работать с **смыслом** текста, а не только с совпадающими словами.

---

## 1. Структура проекта

```text
job_profession_semantic_classifier/
├── train.py                    # обучение модели
├── app.py                      # FastAPI API + веб-UI
├── requirements.txt            # зависимости
├── static/
│   └── index.html              # простой сайт для ввода текста
└── postings.csv                # сюда вы кладёте свой датасет (НЕ входит в архив)
```

Ожидается, что в `postings.csv` есть хотя бы колонки:

- `title`        — название профессии (job title);
- `description`  — текст описания вакансии (job description).

---

## 2. Установка

1. Установите Python 3.10+.
2. Распылуйте архив.
3. Положите файл `postings.csv` в корень проекта (рядом с `train.py`).
4. В терминале перейдите в папку проекта и установите зависимости:

   ```bash
   pip install -r requirements.txt
   ```

> Важно: пакет `sentence-transformers` потянет за собой PyTorch. Первый запуск может занять время
> (скачивание весов модели `all-MiniLM-L6-v2`).

---

## 3. Обучение модели

В корне проекта выполните:

```bash
python train.py
```

Скрипт:

1. Загрузит `postings.csv`.
2. Очистит данные и выберет **топ-30** самых частых профессий (`title`).
3. Разобьёт на train/valid/test.
4. Преобразует текст `description` в эмбеддинги с помощью `sentence-transformers/all-MiniLM-L6-v2`.
5. Обучит `LogisticRegression` поверх эмбеддингов.
6. Посчитает метрики на валидации и тесте.
7. Сохранит артефакты:

   - `classifier.joblib`        — обученный классификатор;
   - `label_encoder.joblib`     — encoder для классов;
   - `embedding_model_name.txt` — имя модели эмбеддингов.

---

## 4. Запуск API и веб-интерфейса

После успешного обучения убедитесь, что в папке лежат:

- `classifier.joblib`
- `label_encoder.joblib`
- `embedding_model_name.txt`

Затем в той же папке выполните:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Сервер будет доступен по адресу:

- Веб-UI: http://localhost:8000/
- API:    http://localhost:8000/predict

---

## 5. Использование через веб-интерфейс

Откройте в браузере:

```text
http://localhost:8000/
```

На странице:

- введите **текст требований или описания вакансии** (на английском);
- нажмите кнопку **"Classify profession"**;
- получите:

  - `Predicted job title` — предсказанная профессия;
  - `Confidence` — уверенность модели;
  - `Top predictions` — топ-5 наиболее вероятных профессий.

Примеры входного текста (для проверки):

```text
We need someone who can write complex SQL queries, work with MongoDB, build ETL pipelines
and create analytical reports for business stakeholders.
```

```text
Looking for a specialist with strong Python, machine learning, and experience deploying models
using FastAPI or Flask. Experience with scikit-learn or TensorFlow is a plus.
```

---

## 6. Использование API напрямую

Пример запроса (после запуска сервера):

```bash
curl -X POST "http://localhost:8000/predict" \

     -H "Content-Type: application/json" \

     -d '{"text": "We need someone who can write SQL queries and work with MongoDB and large datasets."}'
```

Пример ответа:

```json
{
  "predicted_title": "Data Analyst",
  "predicted_index": 3,
  "confidence": 0.83,
  "top_predictions": [
    {"title": "Data Analyst", "probability": 0.83},
    {"title": "Data Engineer", "probability": 0.10},
    {"title": "Software Engineer", "probability": 0.04}
  ]
}
```

---

## 7. Идея проекта (для отчёта / защиты)

- **Цель:** по свободному тексту описания вакансии или требований определять
  стандартизированную категорию профессии (job title).
- **Подход:**
  - используем предобученную трансформер-модель для получения семантических эмбеддингов текста;
  - обучаем поверх эмбеддингов мультиклассовый классификатор (Logistic Regression);
  - деплоим модель как веб-сервис (FastAPI) + простой UI для работодателя.
- **Преимущества:**
  - модель опирается не только на точное совпадение слов, но и на смысл текста;
  - работодатель может вводить произвольное описание — модель выдаёт наиболее подходящую профессию;
  - легко расширяется на новые данные и категории.
