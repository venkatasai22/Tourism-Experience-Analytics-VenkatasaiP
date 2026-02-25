# Tourism Experience Analytics Project Report

## Project Overview
This project analyzes tourism data to predict attraction ratings, classify visit modes, and recommend attractions using machine learning.

## Data Description
- **Transaction Data**: User visits with ratings, visit year/month, mode.
- **User Data**: Geographical information (continent, country, city).
- **Attraction Data**: Attraction details with types and locations.
- Other supporting tables for categories.

## Methodology
1. **Data Cleaning**: Merged datasets, handled missing values, encoded categoricals.
2. **EDA**: Visualized distributions, correlations.
3. **Modeling**:
   - Regression: Random Forest to predict ratings (MSE: 0.0177, R2: 0.5360)
   - Classification: Random Forest for visit mode (Accuracy: 0.3333)
   - Recommendation: Collaborative filtering using user similarity.

## Results
- Regression model predicts ratings based on user and attraction features.
- Classification predicts visit mode from demographics and preferences.
- Recommendations suggest attractions based on similar users' preferences.

## Streamlit App
The app allows users to:
- View EDA visualizations
- Predict attraction ratings
- Predict visit modes
- Get personalized recommendations

## Conclusion
The project demonstrates end-to-end ML pipeline for tourism analytics, providing actionable insights for personalized experiences.