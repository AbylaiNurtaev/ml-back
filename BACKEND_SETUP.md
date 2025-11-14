# Инструкция по запуску бэкенда

## Быстрый старт

### 1. Установка зависимостей

```bash
cd /Users/alpha/Desktop/job_profession_semantic_classifier
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Настройка MongoDB

Создайте файл `.env` в корне проекта (или используйте существующую строку подключения):

```bash
MONGODB_URL=mongodb+srv://abylay:2006@cluster0.gyenczu.mongodb.net/?appName=Cluster0
```

### 3. Проверка наличия модели

Убедитесь, что в корне проекта есть файлы:
- `classifier.joblib`
- `label_encoder.joblib`
- `embedding_model_name.txt`

Если их нет, запустите обучение:
```bash
python train_improved.py
```

### 4. Запуск сервера

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Сервер будет доступен по адресу: `http://localhost:8000`

### 5. Проверка работы

Откройте в браузере:
- API документация: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Тестирование API

### Создание вакансии

```bash
curl -X POST "http://localhost:8000/api/vacancies" \
  -H "Content-Type: application/json" \
  -d '{
    "employer_name": "Test Company",
    "description": "Ищем Python разработчика с опытом работы с Django и PostgreSQL"
  }'
```

### Создание профиля

```bash
curl -X POST "http://localhost:8000/api/profiles" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Иван Иванов",
    "skills": "Python разработчик, 5 лет опыта, Django, PostgreSQL, Docker"
  }'
```

## Структура проекта

```
job_profession_semantic_classifier/
├── app.py                 # Основной файл API
├── requirements.txt       # Зависимости
├── API_README.md          # Полная документация API
├── BACKEND_SETUP.md       # Эта инструкция
├── classifier.joblib      # Обученная модель
├── label_encoder.joblib   # Кодировщик классов
└── embedding_model_name.txt  # Имя модели эмбеддингов
```

## Переменные окружения

- `MONGODB_URL` - Строка подключения к MongoDB (по умолчанию используется встроенная)

## Проблемы и решения

### Ошибка "Не найдены файлы модели"
Запустите обучение: `python train_improved.py`

### Ошибка подключения к MongoDB
Проверьте строку подключения в `.env` файле или в коде `app.py`

### Порт 8000 занят
Используйте другой порт: `uvicorn app:app --port 8001`

## Деплой

Для продакшена рекомендуется использовать:
- **Gunicorn** + **Uvicorn workers** для Linux
- **Docker** для контейнеризации
- **Nginx** как reverse proxy

Пример запуска с Gunicorn:
```bash
gunicorn app:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```


