import joblib
import pandas as pd

from src.config import MODEL_PATH, FEATURES


def test_model_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "age": 45,
        "hypertension": 0,
        "heart_disease": 0,
        "avg_glucose_level": 100.0,
        "bmi": 25.0,
        "gender": "Female",
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "smoking_status": "never smoked"
    }], columns=FEATURES)

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_model_probability():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "age": 45,
        "hypertension": 0,
        "heart_disease": 0,
        "avg_glucose_level": 100.0,
        "bmi": 25.0,
        "gender": "Female",
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "smoking_status": "never smoked"
    }], columns=FEATURES)

    probability = model.predict_proba(sample)

    assert probability.shape == (1, 2)
    assert 0 <= probability[0, 1] <= 1

