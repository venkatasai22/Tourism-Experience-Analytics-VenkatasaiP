import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import os

# Load data
data = pd.read_csv('../data/cleaned_data.csv')

# Create user-item matrix
user_item_matrix = data.pivot_table(index='UserId', columns='AttractionId', values='Rating').fillna(0)

# Compute cosine similarity between users
user_similarity = cosine_similarity(user_item_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

# Function to get recommendations
def get_recommendations(user_id, num_recommendations=5):
    if user_id not in user_similarity_df.index:
        return []
    
    # Get similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).index[1:6]  # top 5 similar
    
    # Get attractions rated by similar users but not by user
    user_rated = set(data[data['UserId'] == user_id]['AttractionId'])
    recommendations = {}
    
    for sim_user in similar_users:
        sim_user_ratings = data[data['UserId'] == sim_user]
        for _, row in sim_user_ratings.iterrows():
            attr = row['AttractionId']
            if attr not in user_rated:
                if attr not in recommendations:
                    recommendations[attr] = 0
                recommendations[attr] += row['Rating'] * user_similarity_df.loc[user_id, sim_user]
    
    # Sort by score
    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return [attr for attr, score in sorted_recs[:num_recommendations]]

# For simplicity, save the user_similarity_df
joblib.dump(user_similarity_df, '../app/user_similarity.pkl')
joblib.dump(user_item_matrix, '../app/user_item_matrix.pkl')

print("Recommendation model (simple collaborative filtering) saved.")