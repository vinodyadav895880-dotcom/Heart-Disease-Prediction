from pathlib import Path
import io
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv"
DATA_PATH = Path("data/heart.csv")
MODEL_PATH = Path("model.joblib")
FALLBACK_CSV = """age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
63,1,3,145,233,1,0,150,0,2.3,0,0,1,1
37,1,2,130,250,0,1,187,0,3.5,0,0,2,1
41,0,1,130,204,0,0,172,0,1.4,2,0,2,1
56,1,1,120,236,0,1,178,0,0.8,2,0,2,1
57,0,0,120,354,0,1,163,1,0.6,2,0,2,1
57,1,0,140,192,0,1,148,0,0.4,1,0,1,1
56,0,1,140,294,0,0,153,0,1.3,1,0,2,1
44,1,1,120,263,0,0,173,0,0.0,2,0,3,1
52,1,2,172,199,1,1,162,0,0.5,2,0,3,1
57,1,0,150,168,0,0,174,0,1.6,1,0,2,1
54,1,0,140,239,0,1,160,0,1.2,1,0,3,1
48,0,2,130,275,0,0,139,0,0.2,1,0,2,1
49,1,1,130,266,0,2,171,0,0.6,1,0,3,1
64,1,3,110,211,0,0,144,1,1.8,1,0,2,1
58,0,2,150,283,1,1,162,0,1.0,2,0,3,1
50,0,2,120,219,0,0,158,0,1.6,1,0,3,1
58,1,2,120,340,0,1,172,0,0.0,2,0,2,1
66,0,3,150,226,0,0,114,0,2.6,1,2,2,0
43,1,0,150,247,0,1,171,0,1.5,2,0,3,0
69,0,2,140,239,0,1,151,0,1.8,2,2,2,0
59,1,0,135,234,0,0,161,0,0.5,1,0,1,0
44,1,1,120,177,0,0,144,1,1.4,2,0,2,0
42,1,0,120,240,0,0,178,0,0.8,1,0,3,0
61,1,0,150,243,0,1,137,1,1.0,1,0,3,0
40,1,2,110,215,0,0,158,0,1.6,1,0,3,0
63,0,2,150,407,0,0,154,0,1.3,2,1,3,1
53,1,0,140,203,1,0,155,1,3.1,0,0,3,1
47,0,3,120,255,0,0,173,0,0.6,2,0,3,0
39,1,1,140,321,0,0,182,0,0.0,2,0,2,0
40,1,0,140,199,0,0,178,0,0.0,2,0,3,0
52,1,0,120,259,0,0,165,0,0.8,1,1,2,1
59,1,1,160,180,0,0,156,0,0.8,1,1,2,1
69,0,0,140,239,0,2,151,0,1.8,2,2,2,0
"""
FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET = "target"


def download_dataset(force: bool = False) -> Path:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        return DATA_PATH

    try:
        df = pd.read_csv(DATA_URL)
    except Exception as exc:
        print(f"Warning: could not download dataset from {DATA_URL}: {exc}")
        df = pd.read_csv(io.StringIO(FALLBACK_CSV))

    df.to_csv(DATA_PATH, index=False)
    return DATA_PATH


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        download_dataset()
    return pd.read_csv(DATA_PATH)


def prepare_data(df: pd.DataFrame):
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must include '{TARGET}' column")
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET].copy()
    return X, y


def train_and_save_model() -> Pipeline:
    df = load_data()
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, zero_division=0)

    joblib.dump(pipeline, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(report)
    return pipeline


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run 'python train.py' first to generate model.joblib."
        )
    return joblib.load(MODEL_PATH)


def preprocess_input(values: dict) -> pd.DataFrame:
    return pd.DataFrame([[float(values[name]) for name in FEATURE_ORDER]], columns=FEATURE_ORDER)


def predict_heart_disease(values: dict) -> dict:
    model = load_model()
    row = preprocess_input(values)
    probability = model.predict_proba(row)[0][1]
    prediction = int(probability >= 0.5)
    return {
        "prediction": prediction,
        "probability": float(probability),
        "label": "Heart Disease" if prediction == 1 else "No Heart Disease",
    }
