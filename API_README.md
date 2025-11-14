# Job Matching API - Документация

REST API для подбора вакансий и соискателей с использованием ML-модели для автоматического определения профессий.

## Базовый URL

```
http://localhost:8000
```

## Автоматическая документация

После запуска сервера доступна интерактивная документация:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Эндпоинты

### 1. Информация об API

**GET** `/`

Получить информацию об API и доступных эндпоинтах.

**Ответ:**

```json
{
  "message": "Job Matching API",
  "version": "1.0.0",
  "endpoints": {
    "vacancies": "/api/vacancies",
    "profiles": "/api/profiles",
    "predict": "/api/predict"
  }
}
```

---

### 2. Предсказание профессии (ML Model)

**POST** `/api/predict`

Предсказать профессию по тексту (для тестирования модели).

**Тело запроса:**

```json
{
  "text": "Нужен разработчик, который умеет работать с Python, Django, PostgreSQL"
}
```

**Обязательные поля:**

- `text` (string) - Текст для предсказания профессии (минимум 20 символов)

**Ответ:**

```json
{
  "predicted_title": "Software Engineer",
  "confidence": 0.85,
  "top_predictions": [
    { "title": "Software Engineer", "probability": 0.85 },
    { "title": "Backend Developer", "probability": 0.12 },
    { "title": "Python Developer", "probability": 0.03 }
  ]
}
```

---

### 3. Вакансии

#### 3.1. Создать вакансию

**POST** `/api/vacancies`

Создать новую вакансию. Система автоматически определит подходящие профессии на основе описания требований.

**Тело запроса:**

```json
{
  "employer_name": "Tech Company Inc.",
  "description": "Ищем опытного разработчика Python с опытом работы с Django, PostgreSQL, Docker. Требуется знание REST API, Git, Linux.",
  "location": "Москва",
  "salary_min": 150000,
  "salary_max": 250000,
  "contact_email": "hr@techcompany.com",
  "contact_phone": "+7 (999) 123-45-67"
}
```

**Обязательные поля:**

- `employer_name` (string) - Название компании
- `description` (string) - Описание требований (минимум 20 символов)

**Опциональные поля:**

- `location` (string) - Местоположение
- `salary_min` (number) - Минимальная зарплата
- `salary_max` (number) - Максимальная зарплата
- `contact_email` (string) - Email для связи
- `contact_phone` (string) - Телефон для связи

**Ответ:**

```json
{
  "id": "507f1f77bcf86cd799439011",
  "employer_name": "Tech Company Inc.",
  "description": "Ищем опытного разработчика Python...",
  "predicted_profession": "Software Engineer",
  "confidence": 0.85,
  "location": "Москва",
  "salary_min": 150000,
  "salary_max": 250000,
  "contact_email": "hr@techcompany.com",
  "contact_phone": "+7 (999) 123-45-67",
  "created_at": "2024-01-15T10:30:00Z"
}
```

#### 3.2. Получить список вакансий

**GET** `/api/vacancies`

Получить список всех вакансий с возможностью фильтрации.

**Query параметры:**

- `profession` (string, optional) - Фильтр по профессии (поиск по подстроке)
- `location` (string, optional) - Фильтр по местоположению (поиск по подстроке)
- `limit` (integer, default: 50, max: 100) - Количество результатов
- `skip` (integer, default: 0) - Пропустить N результатов (для пагинации)

**Примеры запросов:**

```
GET /api/vacancies
GET /api/vacancies?profession=Developer
GET /api/vacancies?location=Москва&limit=20
GET /api/vacancies?profession=Engineer&location=Санкт-Петербург&skip=10&limit=25
```

**Ответ:**

```json
[
  {
    "id": "507f1f77bcf86cd799439011",
    "employer_name": "Tech Company Inc.",
    "description": "Ищем опытного разработчика...",
    "predicted_profession": "Software Engineer",
    "confidence": 0.85,
    "location": "Москва",
    "salary_min": 150000,
    "salary_max": 250000,
    "contact_email": "hr@techcompany.com",
    "contact_phone": "+7 (999) 123-45-67",
    "created_at": "2024-01-15T10:30:00Z"
  }
]
```

#### 3.3. Получить вакансию по ID

**GET** `/api/vacancies/{vacancy_id}`

Получить детальную информацию о конкретной вакансии.

**Пример:**

```
GET /api/vacancies/507f1f77bcf86cd799439011
```

**Ответ:** (аналогичен ответу при создании вакансии)

**Ошибки:**

- `404` - Вакансия не найдена

---

### 4. Профили соискателей

#### 4.1. Создать профиль соискателя

**POST** `/api/profiles`

Создать профиль соискателя. Система автоматически определит подходящие должности на основе описания навыков.

**Тело запроса:**

```json
{
  "name": "Иван Иванов",
  "skills": "Опыт работы с Python 5 лет, Django, PostgreSQL, Docker, REST API, Git. Разрабатывал микросервисы, работал с CI/CD.",
  "location": "Москва",
  "expected_salary": 200000,
  "contact_email": "ivan@example.com",
  "contact_phone": "+7 (999) 765-43-21"
}
```

**Обязательные поля:**

- `name` (string) - Имя соискателя
- `skills` (string) - Описание навыков и опыта (минимум 20 символов)

**Опциональные поля:**

- `location` (string) - Местоположение
- `expected_salary` (number) - Ожидаемая зарплата
- `contact_email` (string) - Email для связи
- `contact_phone` (string) - Телефон для связи

**Ответ:**

```json
{
  "id": "507f1f77bcf86cd799439012",
  "name": "Иван Иванов",
  "skills": "Опыт работы с Python 5 лет...",
  "predicted_profession": "Software Engineer",
  "confidence": 0.92,
  "location": "Москва",
  "expected_salary": 200000,
  "contact_email": "ivan@example.com",
  "contact_phone": "+7 (999) 765-43-21",
  "created_at": "2024-01-15T11:00:00Z"
}
```

#### 4.2. Получить список профилей

**GET** `/api/profiles`

Получить список всех профилей соискателей с возможностью фильтрации.

**Query параметры:**

- `profession` (string, optional) - Фильтр по профессии (поиск по подстроке)
- `location` (string, optional) - Фильтр по местоположению (поиск по подстроке)
- `limit` (integer, default: 50, max: 100) - Количество результатов
- `skip` (integer, default: 0) - Пропустить N результатов (для пагинации)

**Примеры запросов:**

```
GET /api/profiles
GET /api/profiles?profession=Engineer
GET /api/profiles?location=Москва&limit=20
```

**Ответ:** (массив объектов ProfileResponse, аналогично вакансиям)

#### 4.3. Получить профиль по ID

**GET** `/api/profiles/{profile_id}`

Получить детальную информацию о конкретном профиле.

**Пример:**

```
GET /api/profiles/507f1f77bcf86cd799439012
```

**Ошибки:**

- `404` - Профиль не найден

---

### 5. Подбор совпадений (Matching)

#### 5.1. Найти соискателей для вакансии

**GET** `/api/vacancies/{vacancy_id}/matches`

Найти подходящих соискателей для конкретной вакансии. Возвращает профили соискателей, чья профессия совпадает с требуемой для вакансии.

**Query параметры:**

- `limit` (integer, default: 10, max: 50) - Количество результатов

**Пример:**

```
GET /api/vacancies/507f1f77bcf86cd799439011/matches?limit=20
```

**Ответ:** (массив объектов ProfileResponse)

**Ошибки:**

- `404` - Вакансия не найдена
- `400` - У вакансии не определена профессия

#### 5.2. Найти вакансии для соискателя

**GET** `/api/profiles/{profile_id}/matches`

Найти подходящие вакансии для конкретного соискателя. Возвращает вакансии, которые соответствуют профессии соискателя.

**Query параметры:**

- `limit` (integer, default: 10, max: 50) - Количество результатов

**Пример:**

```
GET /api/profiles/507f1f77bcf86cd799439012/matches?limit=15
```

**Ответ:** (массив объектов VacancyResponse)

**Ошибки:**

- `404` - Профиль не найден
- `400` - У профиля не определена профессия

---

## Коды ошибок

- `400` - Неверный запрос (например, слишком короткий текст)
- `404` - Ресурс не найден
- `500` - Внутренняя ошибка сервера

---

## Примеры использования

### Пример 1: Работодатель создает вакансию

```bash
curl -X POST "http://localhost:8000/api/vacancies" \
  -H "Content-Type: application/json" \
  -d '{
    "employer_name": "Tech Company",
    "description": "Нужен опытный Python разработчик с Django",
    "location": "Москва",
    "salary_min": 150000,
    "salary_max": 250000
  }'
```

### Пример 2: Соискатель создает профиль

```bash
curl -X POST "http://localhost:8000/api/profiles" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Иван Иванов",
    "skills": "Python разработчик, 5 лет опыта, Django, PostgreSQL",
    "location": "Москва",
    "expected_salary": 200000
  }'
```

### Пример 3: Найти подходящих соискателей для вакансии

```bash
curl "http://localhost:8000/api/vacancies/{vacancy_id}/matches?limit=10"
```

### Пример 4: Найти подходящие вакансии для соискателя

```bash
curl "http://localhost:8000/api/profiles/{profile_id}/matches?limit=10"
```

### Пример 5: Поиск вакансий по профессии

```bash
curl "http://localhost:8000/api/vacancies?profession=Developer&location=Москва"
```

---

## JavaScript примеры

### Создание вакансии

```javascript
const response = await fetch("http://localhost:8000/api/vacancies", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    employer_name: "Tech Company",
    description: "Ищем Python разработчика с опытом работы с Django",
    location: "Москва",
    salary_min: 150000,
    salary_max: 250000,
  }),
});

const vacancy = await response.json();
console.log(vacancy);
```

### Создание профиля

```javascript
const response = await fetch("http://localhost:8000/api/profiles", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    name: "Иван Иванов",
    skills: "Python разработчик, 5 лет опыта, Django, PostgreSQL",
    location: "Москва",
    expected_salary: 200000,
  }),
});

const profile = await response.json();
console.log(profile);
```

### Поиск совпадений

```javascript
// Найти соискателей для вакансии
const matches = await fetch(
  `http://localhost:8000/api/vacancies/${vacancyId}/matches`
).then((res) => res.json());

// Найти вакансии для соискателя
const vacancies = await fetch(
  `http://localhost:8000/api/profiles/${profileId}/matches`
).then((res) => res.json());
```

---

## Установка и запуск

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Настройка переменных окружения

Создайте файл `.env`:

```
MONGODB_URL=mongodb+srv://abylay:2006@cluster0.gyenczu.mongodb.net/?appName=Cluster0
```

### 3. Запуск сервера

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Сервер будет доступен по адресу: `http://localhost:8000`

---

## Технические детали

- **Framework**: FastAPI
- **База данных**: MongoDB
- **ML модель**: Sentence Transformers + Scikit-learn
- **Формат данных**: JSON
- **Кодировка**: UTF-8

---

## Примечания

1. Минимальная длина текста для предсказания профессии: **20 символов**
2. Все даты возвращаются в формате ISO 8601 (UTC)
3. Поиск по профессии и местоположению выполняется с учетом регистра (case-insensitive)
4. Результаты сортируются по дате создания (новые первыми) или по уверенности модели (для совпадений)
