import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load models
regression_model = joblib.load('regression_model.pkl')
classification_model = joblib.load('classification_model.pkl')
visit_mode_le = joblib.load('visit_mode_le.pkl')
user_similarity_df = joblib.load('user_similarity.pkl')
user_item_matrix = joblib.load('user_item_matrix.pkl')
data_for_rec = pd.read_csv('../data/cleaned_data.csv')

# Function to get recommendations
def get_recommendations(user_id, num_recommendations=5):
    if user_id not in user_similarity_df.index:
        return []
    
    # Get similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).index[1:6]  # top 5 similar
    
    # Get attractions rated by similar users but not by user
    user_rated = set(data_for_rec[data_for_rec['UserId'] == user_id]['AttractionId'])
    recommendations = {}
    
    for sim_user in similar_users:
        sim_user_ratings = data_for_rec[data_for_rec['UserId'] == sim_user]
        for _, row in sim_user_ratings.iterrows():
            attr = row['AttractionId']
            if attr not in user_rated:
                if attr not in recommendations:
                    recommendations[attr] = 0
                recommendations[attr] += row['Rating'] * user_similarity_df.loc[user_id, sim_user]
    
    # Sort by score
    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return sorted_recs[:num_recommendations]

# Load data
data = pd.read_csv('../data/cleaned_data.csv')
continent_options = data['Continent'].unique()
attraction_type_options = data['AttractionType'].unique()
visit_mode_options = data['VisitMode'].unique()

st.title("Tourism Experience Analytics")

st.sidebar.header("Navigation")
page = st.sidebar.selectbox("Choose a page", ["EDA", "Predictions", "Recommendations"])

if page == "EDA":
    st.header("Exploratory Data Analysis")
    st.image("../docs/user_continent_dist.png", caption="User Distribution Across Continents")
    st.image("../docs/attraction_type_popularity.png", caption="Attraction Type Popularity")
    st.image("../docs/rating_distribution.png", caption="Rating Distribution")
    st.image("../docs/correlation_heatmap.png", caption="Correlation Heatmap")
    st.image("../docs/visit_mode_continent.png", caption="Visit Mode by Continent")

elif page == "Predictions":
    st.header("Predictions")
    
    # Inputs for regression
    st.subheader("Predict Attraction Rating")
    continent = st.selectbox("Continent", continent_options)
    attraction_type = st.selectbox("Attraction Type", attraction_type_options)
    visit_mode = st.selectbox("Visit Mode", visit_mode_options)
    visit_year = st.slider("Visit Year", 2020, 2023, 2022)
    visit_month = st.slider("Visit Month", 1, 12, 6)
    user_avg_rating = st.slider("User Average Rating", 1.0, 5.0, 4.0)
    
    # Encode
    continent_encoded = data[data['Continent'] == continent]['Continent_encoded'].iloc[0]
    attraction_encoded = data[data['AttractionType'] == attraction_type]['AttractionType_encoded'].iloc[0]
    visit_encoded = data[data['VisitMode'] == visit_mode]['VisitMode_encoded'].iloc[0]
    
    input_data = pd.DataFrame([[continent_encoded, attraction_encoded, visit_encoded, visit_year, visit_month, user_avg_rating]], 
                              columns=['Continent_encoded', 'AttractionType_encoded', 'VisitMode_encoded', 'VisitYear', 'VisitMonth', 'UserAvgRating'])
    
    if st.button("Predict Rating"):
        pred = regression_model.predict(input_data)[0]
        st.write(f"Predicted Rating: {pred:.2f}")
    
    # Classification: Predict Visit Mode
    st.subheader("Predict Visit Mode")
    continent_c = st.selectbox("Continent for Visit Mode", continent_options, key='c')
    attraction_c = st.selectbox("Attraction Type for Visit Mode", attraction_type_options, key='a')
    visit_year_c = st.slider("Visit Year for Visit Mode", 2020, 2023, 2022, key='y')
    visit_month_c = st.slider("Visit Month for Visit Mode", 1, 12, 6, key='m')
    rating_c = st.slider("Rating for Visit Mode", 1.0, 5.0, 4.0, key='r')
    user_avg_c = st.slider("User Avg Rating for Visit Mode", 1.0, 5.0, 4.0, key='u')
    
    continent_encoded_c = data[data['Continent'] == continent_c]['Continent_encoded'].iloc[0]
    attraction_encoded_c = data[data['AttractionType'] == attraction_c]['AttractionType_encoded'].iloc[0]
    
    input_data_c = pd.DataFrame([[continent_encoded_c, attraction_encoded_c, visit_year_c, visit_month_c, rating_c, user_avg_c]], 
                                columns=['Continent_encoded', 'AttractionType_encoded', 'VisitYear', 'VisitMonth', 'Rating', 'UserAvgRating'])
    
    if st.button("Predict Visit Mode"):
        pred_encoded = classification_model.predict(input_data_c)[0]
        pred_mode = visit_mode_le.inverse_transform([pred_encoded])[0]
        st.write(f"Predicted Visit Mode: {pred_mode}")

elif page == "Recommendations":
    st.header("Recommendations")
    # For simplicity, select a user
    user_ids = data['UserId'].unique()
    user_id = st.selectbox("Select User ID", user_ids)
    
    if st.button("Get Recommendations"):
        recs = get_recommendations(user_id)
        st.write("Top 5 Recommended Attractions:")
        for attr_id, score in recs:
            attr_name = data[data['AttractionId'] == attr_id]['Attraction'].iloc[0]
            st.write(f"{attr_name}: {score:.2f}")