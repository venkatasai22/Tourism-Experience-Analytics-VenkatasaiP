import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Load data
data_dir = '../data/'

continent = pd.read_csv(os.path.join(data_dir, 'continent.csv'))
region = pd.read_csv(os.path.join(data_dir, 'region.csv'))
country = pd.read_csv(os.path.join(data_dir, 'country.csv'))
city = pd.read_csv(os.path.join(data_dir, 'city.csv'))
attraction_type = pd.read_csv(os.path.join(data_dir, 'attraction_type.csv'))
visit_mode = pd.read_csv(os.path.join(data_dir, 'visit_mode.csv'))
attraction = pd.read_csv(os.path.join(data_dir, 'attraction.csv'))
user = pd.read_csv(os.path.join(data_dir, 'user.csv'))
transaction = pd.read_csv(os.path.join(data_dir, 'transaction.csv'))

# Convert IDs to int
id_cols = ['ContinentId', 'RegionId', 'CountryId', 'CityId', 'AttractionTypeId', 'VisitModeId', 'AttractionId', 'AttractionCityId', 'UserId']
for df in [continent, region, country, city, attraction_type, visit_mode, attraction, user, transaction]:
    for col in id_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

# Merge user data with geographical info
user_merged = user.merge(city, on='CityId', how='left', suffixes=('', '_city')) \
                   .merge(country, on='CountryId', how='left', suffixes=('', '_country')) \
                   .merge(region, on='RegionId', how='left', suffixes=('', '_region')) \
                   .merge(continent, on='ContinentId', how='left', suffixes=('', '_continent'))

# Merge attraction data
attraction_merged = attraction.merge(city, left_on='AttractionCityId', right_on='CityId', how='left', suffixes=('', '_attr')) \
                              .merge(attraction_type, on='AttractionTypeId', how='left')

# Merge transaction with user and attraction
data = transaction.merge(user_merged, on='UserId', how='left') \
                  .merge(attraction_merged, on='AttractionId', how='left')

# Handle missing values
data.dropna(inplace=True)  # For simplicity, drop missing; in real, impute

# Feature engineering
# Encode categorical variables
le_visit_mode = LabelEncoder()
data['VisitMode_encoded'] = le_visit_mode.fit_transform(data['VisitMode'])

le_continent = LabelEncoder()
data['Continent_encoded'] = le_continent.fit_transform(data['Continent'])

le_attraction_type = LabelEncoder()
data['AttractionType_encoded'] = le_attraction_type.fit_transform(data['AttractionType'])

# Aggregate user-level features
user_avg_rating = data.groupby('UserId')['Rating'].mean().reset_index()
user_avg_rating.rename(columns={'Rating': 'UserAvgRating'}, inplace=True)
data = data.merge(user_avg_rating, on='UserId', how='left')

# Normalize numerical features
scaler = StandardScaler()
data['Rating_scaled'] = scaler.fit_transform(data[['Rating']])

# Save cleaned data
data.to_csv(os.path.join(data_dir, 'cleaned_data.csv'), index=False)

print("Data cleaning and preprocessing completed. Cleaned data saved to cleaned_data.csv")