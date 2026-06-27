import streamlit as st
from src.model import FEATURE_ORDER, load_model, predict_heart_disease


def sidebar_input() -> dict:
    inputs = {
        "age": st.sidebar.number_input("Age", min_value=1, max_value=120, value=50),
        "sex": st.sidebar.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male"),
        "cp": st.sidebar.selectbox("Chest Pain Type", [0, 1, 2, 3]),
        "trestbps": st.sidebar.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=130),
        "chol": st.sidebar.number_input("Cholesterol", min_value=100, max_value=600, value=250),
        "fbs": st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1]),
        "restecg": st.sidebar.selectbox("Resting ECG", [0, 1, 2]),
        "thalach": st.sidebar.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150),
        "exang": st.sidebar.selectbox("Exercise Induced Angina", [0, 1]),
        "oldpeak": st.sidebar.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, format="%.1f"),
        "slope": st.sidebar.selectbox("Slope of ST Segment", [0, 1, 2]),
        "ca": st.sidebar.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4]),
        "thal": st.sidebar.selectbox("Thalassemia", [0, 1, 2, 3]),
    }
    return inputs


def main():
    st.set_page_config(page_title="Heart Disease Prediction", layout="centered")
    st.title("Heart Disease Prediction")
    st.write(
        "Use the sidebar to enter patient details, then click Predict to estimate heart disease risk."
    )

    try:
        model = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python train.py` to train the model first.")
        return

    values = sidebar_input()
    if st.button("Predict"):
        result = predict_heart_disease(values)
        st.metric("Prediction", result["label"])
        st.progress(result["probability"])
        st.write(f"Probability of heart disease: {result['probability'] * 100:.1f}%")

    st.write("---")
    st.subheader("Current feature order")
    st.write(FEATURE_ORDER)


if __name__ == "__main__":
    main()
