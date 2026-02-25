# Tourism Experience Analytics Project

This project analyzes tourism data to provide personalized recommendations, predict user satisfaction, and classify user behavior.

## Project Structure
- `data/`: Contains the dataset CSV files
- `src/`: Source code for data preprocessing, EDA, and modeling
- `app/`: Streamlit application
- `docs/`: Documentation and plots

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Run data preprocessing: `python src/data_preprocessing.py`
3. Run EDA: `python src/eda.py`
4. Train models: `python src/regression_model.py`, `python src/classification_model.py`, `python src/recommendation_model.py`
5. Run app: `streamlit run app/app.py`

## Features
- Regression: Predict attraction ratings
- Classification: Predict visit mode
- Recommendation: Suggest attractions using collaborative filtering
- EDA: Visualizations of data insights

## Evaluation
- Regression: MSE, R2
- Classification: Accuracy, F1-score
- Recommendation: RMSE, MAE