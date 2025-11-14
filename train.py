import os
import json
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_auc_score,
    log_loss,
    confusion_matrix,
)

from sentence_transformers import SentenceTransformer
import joblib


# ----------------- Константы -----------------
TARGET_COL = "title"
TEXT_COL = "description"

# Сколько самых частых профессий оставляем
N_TOP_CLASSES = 200

# Модель эмбеддингов
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Файл, куда сохраним метрики
METRICS_JSON_PATH = "metrics.json"
CONFUSION_MATRIX_CSV_PATH = "confusion_matrix.csv"


# ----------------- Загрузка и препроцессинг -----------------
def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Файл {csv_path} не найден. Поместите postings.csv в корень проекта."
        )
    df = pd.read_csv(csv_path)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COL not in df.columns or TEXT_COL not in df.columns:
        raise ValueError(
            f"Ожидались колонки '{TARGET_COL}' и '{TEXT_COL}' в датасете."
        )

    # Удаляем пропуски по целевой и тексту
    df = df.dropna(subset=[TARGET_COL, TEXT_COL]).copy()

    # Приводим текст к строке и убираем пустые
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df = df[df[TEXT_COL].str.strip() != ""]

    print("Всего записей после очистки:", len(df))
    print("Уникальных профессий (title):", df[TARGET_COL].nunique())

    # Статистика по классам
    class_counts = df[TARGET_COL].value_counts()
    print("\nТоп-20 профессий:")
    print(class_counts.head(20))

    # Оставляем только топ-N по частоте
    top_classes = class_counts.head(N_TOP_CLASSES).index.tolist()
    df_top = df[df[TARGET_COL].isin(top_classes)].copy()

    print("\nПосле отбора топ-N классов:")
    print("Размер:", df_top.shape)
    print("Число классов:", df_top[TARGET_COL].nunique())

    return df_top


def encode_texts(model: SentenceTransformer, texts, batch_size: int = 64) -> np.ndarray:
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
    )
    return np.array(embeddings)


# ----------------- Оценка одной модели -----------------
def evaluate_model(name, model, X_train, y_train, X_valid, y_valid):
    print(f"\n========== Модель: {name} ==========")

    # Обучение
    model.fit(X_train, y_train)

    # Предсказания на валидации
    y_pred = model.predict(X_valid)

    # Базовые метрики
    acc = accuracy_score(y_valid, y_pred)
    prec = precision_score(y_valid, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_valid, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_valid, y_pred, average="macro", zero_division=0)

    print(f"Accuracy:        {acc:.4f}")
    print(f"Precision macro: {prec:.4f}")
    print(f"Recall macro:    {rec:.4f}")
    print(f"F1 macro:        {f1:.4f}")

    # ROC-AUC и log-loss (если доступен predict_proba)
    roc_auc = None
    ll = None
    y_proba = None

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_valid)
            # Для multiclass
            roc_auc = roc_auc_score(y_valid, y_proba, multi_class="ovr")
            ll = log_loss(y_valid, y_proba)
            print(f"ROC-AUC (ovr):   {roc_auc:.4f}")
            print(f"Log-loss:       {ll:.4f}")
        except Exception as e:
            print(f"Не удалось посчитать ROC-AUC/log-loss для {name}: {e}")

    print("\nClassification report (validation):")
    print(classification_report(y_valid, y_pred, zero_division=0))

    return {
        "model": model,
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "roc_auc_ovr": roc_auc,
        "log_loss": ll,
    }


# ----------------- Основной скрипт -----------------
def main():
    csv_path = "postings.csv"

    print("=== Шаг 1. Загрузка данных ===")
    df = load_data(csv_path)

    print("\n=== Шаг 2. Предобработка и выбор топ-классов ===")
    df_top = preprocess(df)

    X_text = df_top[TEXT_COL].values
    y_raw = df_top[TARGET_COL].values

    # Кодируем классы
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    # Разделение на train / valid / test
    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        X_text,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    X_valid_text, X_test_text, y_valid, y_test = train_test_split(
        X_temp_text,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    print("\nРазбиение:")
    print("Train:", len(X_train_text))
    print("Valid:", len(X_valid_text))
    print("Test:", len(X_test_text))

    print("\n=== Шаг 3. Загрузка sentence-transformer модели ===")
    st_model = SentenceTransformer(MODEL_NAME)
    print(f"Модель эмбеддингов: {MODEL_NAME}")

    print("\n=== Шаг 4. Векторизация текстов в эмбеддинги ===")
    X_train_emb = encode_texts(st_model, X_train_text)
    X_valid_emb = encode_texts(st_model, X_valid_text)
    X_test_emb = encode_texts(st_model, X_test_text)

    print("Размер эмбеддингов:")
    print("X_train_emb:", X_train_emb.shape)
    print("X_valid_emb:", X_valid_emb.shape)
    print("X_test_emb:", X_test_emb.shape)

    # ----------------- Набор моделей (5 штук из C1–C9) -----------------
    # C3: Multinomial Logistic Regression
    logreg = LogisticRegression(
        max_iter=4000,
        n_jobs=-1,
        multi_class="multinomial",
        C=2.0,
        class_weight="balanced",
    )

    # C9: SVM (LinearSVC)
    svm = LinearSVC()

    # C5: Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )

    # C4: Decision Tree
    dt = DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
    )

    # C2: Gaussian Naive Bayes
    gnb = GaussianNB()

    models = {
        "LogisticRegression": logreg,
        "LinearSVC": svm,
        "RandomForest": rf,
        "DecisionTree": dt,
        "GaussianNB": gnb,
    }

    print("\n=== Шаг 5. Обучение и сравнение моделей (model selection) ===")
    results = {}
    for name, model in models.items():
        res = evaluate_model(name, model, X_train_emb, y_train, X_valid_emb, y_valid)
        results[name] = res

    # Выбор лучшей модели по F1_macro
    best_name = max(results.keys(), key=lambda n: results[n]["f1_macro"])
    best_info = results[best_name]
    best_model_trained = best_info["model"]

    print("\n=== ЛУЧШАЯ МОДЕЛЬ НА ВАЛИДАЦИИ ===")
    print("Модель:", best_name)
    print("F1 macro (valid):", f"{best_info['f1_macro']:.4f}")

    # ----------------- Обучение лучшей модели на train+valid -----------------
    print("\n=== Шаг 6. Переобучение лучшей модели на train+valid ===")
    X_train_full_emb = np.vstack([X_train_emb, X_valid_emb])
    y_train_full = np.concatenate([y_train, y_valid])

    # Создаём новый экземпляр той же модели с теми же параметрами
    BestModelClass = type(best_model_trained)
    best_params = best_model_trained.get_params()
    best_model = BestModelClass(**best_params)
    best_model.fit(X_train_full_emb, y_train_full)

    # ----------------- Оценка на тесте -----------------
    print("\n=== Шаг 7. Оценка лучшей модели на тесте ===")
    y_test_pred = best_model.predict(X_test_emb)

    acc_t = accuracy_score(y_test, y_test_pred)
    prec_t = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
    rec_t = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
    f1_t = f1_score(y_test, y_test_pred, average="macro", zero_division=0)

    roc_auc_t = None
    ll_t = None

    if hasattr(best_model, "predict_proba"):
        try:
            y_test_proba = best_model.predict_proba(X_test_emb)
            roc_auc_t = roc_auc_score(y_test, y_test_proba, multi_class="ovr")
            ll_t = log_loss(y_test, y_test_proba)
        except Exception as e:
            print(f"Не удалось посчитать ROC-AUC/log-loss на тесте: {e}")

    print(f"Accuracy (test):        {acc_t:.4f}")
    print(f"Precision macro (test): {prec_t:.4f}")
    print(f"Recall macro (test):    {rec_t:.4f}")
    print(f"F1 macro (test):        {f1_t:.4f}")
    if roc_auc_t is not None:
        print(f"ROC-AUC (ovr, test):   {roc_auc_t:.4f}")
    if ll_t is not None:
        print(f"Log-loss (test):       {ll_t:.4f}")

    print("\nClassification report (test):")
    print(classification_report(y_test, y_test_pred, zero_division=0))

    # ----------------- Confusion matrix -----------------
    print("\n=== Шаг 8. Confusion matrix на тесте ===")
    cm = confusion_matrix(y_test, y_test_pred)
    print("Confusion matrix shape:", cm.shape)

    # Сохраняем confusion matrix в CSV
    # Строки и столбцы соответствуют label_encoder.classes_
    labels = label_encoder.classes_
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(CONFUSION_MATRIX_CSV_PATH, encoding="utf-8")
    print(f"Confusion matrix сохранена в {CONFUSION_MATRIX_CSV_PATH}")

    # ----------------- Сохранение артефактов -----------------
    print("\n=== Шаг 9. Сохранение артефактов ===")
    joblib.dump(best_model, "classifier.joblib")
    joblib.dump(label_encoder, "label_encoder.joblib")

    with open("embedding_model_name.txt", "w", encoding="utf-8") as f:
        f.write(MODEL_NAME)

    # Сохраняем метрики в JSON для отчёта
    metrics = {
        "model_selection": {
            name: {
                "accuracy": float(r["accuracy"]),
                "precision_macro": float(r["precision_macro"]),
                "recall_macro": float(r["recall_macro"]),
                "f1_macro": float(r["f1_macro"]),
                "roc_auc_ovr": None if r["roc_auc_ovr"] is None else float(r["roc_auc_ovr"]),
                "log_loss": None if r["log_loss"] is None else float(r["log_loss"]),
            }
            for name, r in results.items()
        },
        "best_model_name": best_name,
        "test_metrics": {
            "accuracy": float(acc_t),
            "precision_macro": float(prec_t),
            "recall_macro": float(rec_t),
            "f1_macro": float(f1_t),
            "roc_auc_ovr": None if roc_auc_t is None else float(roc_auc_t),
            "log_loss": None if ll_t is None else float(ll_t),
        },
    }

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print("Сохранены файлы:")
    print(" - classifier.joblib")
    print(" - label_encoder.joblib")
    print(" - embedding_model_name.txt")
    print(f" - {CONFUSION_MATRIX_CSV_PATH}")
    print(f" - {METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()
