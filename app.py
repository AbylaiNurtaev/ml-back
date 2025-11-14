from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
from bson import ObjectId
from typing import Optional, List
from datetime import datetime
import numpy as np
import joblib
import os
import re
from dotenv import load_dotenv

load_dotenv()

# ----------------- Загрузка модели -----------------
CLASSIFIER_PATH = "classifier.joblib"
LABEL_ENCODER_PATH = "label_encoder.joblib"
EMBEDDING_MODEL_NAME_PATH = "embedding_model_name.txt"

if not (os.path.exists(CLASSIFIER_PATH) and os.path.exists(LABEL_ENCODER_PATH) and os.path.exists(EMBEDDING_MODEL_NAME_PATH)):
    raise FileNotFoundError(
        "Не найдены файлы модели. Сначала запустите train.py, чтобы создать "
        "classifier.joblib, label_encoder.joblib и embedding_model_name.txt."
    )

classifier = joblib.load(CLASSIFIER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

with open(EMBEDDING_MODEL_NAME_PATH, "r", encoding="utf-8") as f:
    embedding_model_name = f.read().strip()

embedding_model = SentenceTransformer(embedding_model_name)

# ----------------- Подключение к MongoDB -----------------
MONGODB_URL = os.getenv("MONGODB_URL", "mongodb+srv://abylay:2006@cluster0.gyenczu.mongodb.net/?appName=Cluster0")
client = MongoClient(MONGODB_URL)
db = client["job_matching_db"]
vacancies_collection = db["vacancies"]
profiles_collection = db["profiles"]

# ----------------- Вспомогательные функции -----------------
def clean_text(text: str) -> str:
    """Очистка и нормализация текста (такая же, как при обучении)"""
    if not isinstance(text, str):
        return ""
    
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\!\?\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text[:2000]
    
    return text.strip()


def predict_profession(text: str) -> dict:
    """Предсказание профессии по тексту"""
    text = clean_text(text)
    if len(text) < 20:
        raise ValueError("Текст слишком короткий (минимум 20 символов)")

    emb = embedding_model.encode([text], normalize_embeddings=True)
    
    if hasattr(classifier, "predict_proba"):
        proba = classifier.predict_proba(emb)[0]
        predicted_idx = int(np.argmax(proba))
        confidence = float(proba[predicted_idx])
        
        top_k = min(5, len(proba))
        top_indices = np.argsort(proba)[::-1][:top_k]
        top_titles = label_encoder.inverse_transform(top_indices)
        top_probs = [float(proba[i]) for i in top_indices]
        
        return {
            "predicted_title": label_encoder.inverse_transform([predicted_idx])[0],
            "confidence": confidence,
            "top_predictions": [
                {"title": t, "probability": p}
                for t, p in zip(top_titles, top_probs)
            ]
        }
    else:
        predicted_idx = int(classifier.predict(emb)[0])
        return {
            "predicted_title": label_encoder.inverse_transform([predicted_idx])[0],
            "confidence": None,
            "top_predictions": []
        }


# ----------------- FastAPI приложение -----------------
app = FastAPI(
    title="Job Matching API",
    description="API для подбора вакансий и соискателей",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------- Модели данных (Pydantic) -----------------
class VacancyCreate(BaseModel):
    employer_name: str = Field(..., description="Название компании/работодателя")
    description: str = Field(..., description="Описание требований к кандидату")
    location: Optional[str] = Field(None, description="Местоположение")
    salary_min: Optional[float] = Field(None, description="Минимальная зарплата")
    salary_max: Optional[float] = Field(None, description="Максимальная зарплата")
    contact_email: Optional[str] = Field(None, description="Email для связи")
    contact_phone: Optional[str] = Field(None, description="Телефон для связи")


class ProfileCreate(BaseModel):
    name: str = Field(..., description="Имя соискателя")
    skills: str = Field(..., description="Описание навыков и опыта")
    location: Optional[str] = Field(None, description="Местоположение")
    expected_salary: Optional[float] = Field(None, description="Ожидаемая зарплата")
    contact_email: Optional[str] = Field(None, description="Email для связи")
    contact_phone: Optional[str] = Field(None, description="Телефон для связи")


class VacancyResponse(BaseModel):
    id: str
    employer_name: str
    description: str
    predicted_profession: str
    confidence: Optional[float]
    location: Optional[str]
    salary_min: Optional[float]
    salary_max: Optional[float]
    contact_email: Optional[str]
    contact_phone: Optional[str]
    created_at: datetime


class ProfileResponse(BaseModel):
    id: str
    name: str
    skills: str
    predicted_profession: str
    confidence: Optional[float]
    location: Optional[str]
    expected_salary: Optional[float]
    contact_email: Optional[str]
    contact_phone: Optional[str]
    created_at: datetime


# ----------------- API Эндпоинты -----------------

@app.get("/")
def root():
    """Информация об API"""
    return {
        "message": "Job Matching API",
        "version": "1.0.0",
        "endpoints": {
            "vacancies": "/api/vacancies",
            "profiles": "/api/profiles",
            "predict": "/api/predict"
        }
    }


class PredictRequest(BaseModel):
    text: str = Field(..., description="Текст для предсказания профессии")


@app.post("/api/predict", tags=["ML Model"])
def predict_profession_endpoint(request: PredictRequest):
    """
    Предсказание профессии по тексту (для тестирования модели)
    """
    try:
        result = predict_profession(request.text)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при предсказании: {str(e)}")


@app.post("/api/vacancies", response_model=VacancyResponse, tags=["Vacancies"])
def create_vacancy(vacancy: VacancyCreate):
    """
    Создание вакансии работодателем
    
    Система автоматически определит подходящие профессии на основе описания требований.
    """
    try:
        # Предсказание профессии
        prediction = predict_profession(vacancy.description)
        
        # Создание документа в MongoDB
        vacancy_doc = {
            "employer_name": vacancy.employer_name,
            "description": vacancy.description,
            "predicted_profession": prediction["predicted_title"],
            "confidence": prediction["confidence"],
            "top_predictions": prediction["top_predictions"],
            "location": vacancy.location,
            "salary_min": vacancy.salary_min,
            "salary_max": vacancy.salary_max,
            "contact_email": vacancy.contact_email,
            "contact_phone": vacancy.contact_phone,
            "created_at": datetime.utcnow()
        }
        
        result = vacancies_collection.insert_one(vacancy_doc)
        vacancy_doc["id"] = str(result.inserted_id)
        
        return VacancyResponse(**vacancy_doc)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при создании вакансии: {str(e)}")


@app.get("/api/vacancies", response_model=List[VacancyResponse], tags=["Vacancies"])
def get_vacancies(
    profession: Optional[str] = Query(None, description="Фильтр по профессии"),
    location: Optional[str] = Query(None, description="Фильтр по местоположению"),
    limit: int = Query(50, ge=1, le=100, description="Количество результатов"),
    skip: int = Query(0, ge=0, description="Пропустить N результатов")
):
    """
    Получить список вакансий
    
    Поддерживает фильтрацию по профессии и местоположению.
    """
    try:
        query = {}
        if profession:
            query["predicted_profession"] = {"$regex": profession, "$options": "i"}
        if location:
            query["location"] = {"$regex": location, "$options": "i"}
        
        cursor = vacancies_collection.find(query).sort("created_at", -1).skip(skip).limit(limit)
        vacancies = []
        
        for doc in cursor:
            doc["id"] = str(doc["_id"])
            del doc["_id"]
            vacancies.append(VacancyResponse(**doc))
        
        return vacancies
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при получении вакансий: {str(e)}")


@app.get("/api/vacancies/{vacancy_id}", response_model=VacancyResponse, tags=["Vacancies"])
def get_vacancy(vacancy_id: str):
    """Получить вакансию по ID"""
    try:
        doc = vacancies_collection.find_one({"_id": ObjectId(vacancy_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Вакансия не найдена")
        
        doc["id"] = str(doc["_id"])
        del doc["_id"]
        return VacancyResponse(**doc)
    except HTTPException:
        raise
    except Exception as e:
        if "invalid" in str(e).lower() or "badly" in str(e).lower():
            raise HTTPException(status_code=400, detail="Неверный формат ID")
        raise HTTPException(status_code=500, detail=f"Ошибка при получении вакансии: {str(e)}")


@app.post("/api/profiles", response_model=ProfileResponse, tags=["Profiles"])
def create_profile(profile: ProfileCreate):
    """
    Создание профиля соискателя
    
    Система автоматически определит подходящие должности на основе описания навыков.
    """
    try:
        # Предсказание профессии
        prediction = predict_profession(profile.skills)
        
        # Создание документа в MongoDB
        profile_doc = {
            "name": profile.name,
            "skills": profile.skills,
            "predicted_profession": prediction["predicted_title"],
            "confidence": prediction["confidence"],
            "top_predictions": prediction["top_predictions"],
            "location": profile.location,
            "expected_salary": profile.expected_salary,
            "contact_email": profile.contact_email,
            "contact_phone": profile.contact_phone,
            "created_at": datetime.utcnow()
        }
        
        result = profiles_collection.insert_one(profile_doc)
        profile_doc["id"] = str(result.inserted_id)
        
        return ProfileResponse(**profile_doc)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при создании профиля: {str(e)}")


@app.get("/api/profiles", response_model=List[ProfileResponse], tags=["Profiles"])
def get_profiles(
    profession: Optional[str] = Query(None, description="Фильтр по профессии"),
    location: Optional[str] = Query(None, description="Фильтр по местоположению"),
    limit: int = Query(50, ge=1, le=100, description="Количество результатов"),
    skip: int = Query(0, ge=0, description="Пропустить N результатов")
):
    """
    Получить список профилей соискателей
    
    Поддерживает фильтрацию по профессии и местоположению.
    """
    try:
        query = {}
        if profession:
            query["predicted_profession"] = {"$regex": profession, "$options": "i"}
        if location:
            query["location"] = {"$regex": location, "$options": "i"}
        
        cursor = profiles_collection.find(query).sort("created_at", -1).skip(skip).limit(limit)
        profiles = []
        
        for doc in cursor:
            doc["id"] = str(doc["_id"])
            del doc["_id"]
            profiles.append(ProfileResponse(**doc))
        
        return profiles
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при получении профилей: {str(e)}")


@app.get("/api/profiles/{profile_id}", response_model=ProfileResponse, tags=["Profiles"])
def get_profile(profile_id: str):
    """Получить профиль соискателя по ID"""
    try:
        doc = profiles_collection.find_one({"_id": ObjectId(profile_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Профиль не найден")
        
        doc["id"] = str(doc["_id"])
        del doc["_id"]
        return ProfileResponse(**doc)
    except HTTPException:
        raise
    except Exception as e:
        if "invalid" in str(e).lower() or "badly" in str(e).lower():
            raise HTTPException(status_code=400, detail="Неверный формат ID")
        raise HTTPException(status_code=500, detail=f"Ошибка при получении профиля: {str(e)}")


@app.get("/api/vacancies/{vacancy_id}/matches", response_model=List[ProfileResponse], tags=["Matching"])
def get_matching_profiles(vacancy_id: str, limit: int = Query(10, ge=1, le=50)):
    """
    Найти подходящих соискателей для вакансии
    
    Возвращает профили соискателей, чья профессия совпадает с требуемой для вакансии.
    """
    try:
        vacancy = vacancies_collection.find_one({"_id": ObjectId(vacancy_id)})
        if not vacancy:
            raise HTTPException(status_code=404, detail="Вакансия не найдена")
        
        required_profession = vacancy.get("predicted_profession")
        if not required_profession:
            raise HTTPException(status_code=400, detail="У вакансии не определена профессия")
        
        # Поиск профилей с подходящей профессией
        query = {"predicted_profession": {"$regex": required_profession, "$options": "i"}}
        
        cursor = profiles_collection.find(query).sort("confidence", -1).limit(limit)
        profiles = []
        
        for doc in cursor:
            doc["id"] = str(doc["_id"])
            del doc["_id"]
            profiles.append(ProfileResponse(**doc))
        
        return profiles
    except HTTPException:
        raise
    except Exception as e:
        if "invalid" in str(e).lower() or "badly" in str(e).lower():
            raise HTTPException(status_code=400, detail="Неверный формат ID")
        raise HTTPException(status_code=500, detail=f"Ошибка при поиске совпадений: {str(e)}")


@app.get("/api/profiles/{profile_id}/matches", response_model=List[VacancyResponse], tags=["Matching"])
def get_matching_vacancies(profile_id: str, limit: int = Query(10, ge=1, le=50)):
    """
    Найти подходящие вакансии для соискателя
    
    Возвращает вакансии, которые соответствуют профессии соискателя.
    """
    try:
        profile = profiles_collection.find_one({"_id": ObjectId(profile_id)})
        if not profile:
            raise HTTPException(status_code=404, detail="Профиль не найден")
        
        profile_profession = profile.get("predicted_profession")
        if not profile_profession:
            raise HTTPException(status_code=400, detail="У профиля не определена профессия")
        
        # Поиск вакансий с подходящей профессией
        query = {"predicted_profession": {"$regex": profile_profession, "$options": "i"}}
        
        cursor = vacancies_collection.find(query).sort("confidence", -1).limit(limit)
        vacancies = []
        
        for doc in cursor:
            doc["id"] = str(doc["_id"])
            del doc["_id"]
            vacancies.append(VacancyResponse(**doc))
        
        return vacancies
    except HTTPException:
        raise
    except Exception as e:
        if "invalid" in str(e).lower() or "badly" in str(e).lower():
            raise HTTPException(status_code=400, detail="Неверный формат ID")
        raise HTTPException(status_code=500, detail=f"Ошибка при поиске совпадений: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
