# Heart Disease Prediction

This project predicts heart disease using patient health features and a trained machine learning model.

## Setup

1. Install dependencies:
   ```bash
   ./venv/bin/python -m pip install --upgrade pip setuptools wheel
   ./venv/bin/python -m pip install -r requirements.txt
   ```

2. Train the model:
   ```bash
   ./venv/bin/python train.py
   ```

3. Run the Streamlit app:
   ```bash
   ./venv/bin/python -m streamlit run app.py
   ```

## Files

- `train.py` - downloads or loads the dataset, trains a balanced Random Forest model, and saves `model.joblib`
- `app.py` - Streamlit interface for inputting patient features and getting a heart disease prediction
- `src/model.py` - data loading, preprocessing, training, prediction, and model persistence
- `heart_disease_prediction.py` - optional evaluation script comparing several classifiers
- `data/heart.csv` - dataset used by the project

## Notes

- The training uses class weights to handle class imbalance.
- If the remote dataset download fails, a fallback sample dataset is used.
- Use `./venv/bin/python -m streamlit run app.py` when Streamlit is not installed globally.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

## Author

Vinod Yadav

