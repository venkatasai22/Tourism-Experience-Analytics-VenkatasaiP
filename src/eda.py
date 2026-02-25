import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned data
data = pd.read_csv('../data/cleaned_data.csv')

# Set style
sns.set_style('whitegrid')

# 1. User distribution across continents
plt.figure(figsize=(10,6))
sns.countplot(data=data, x='Continent', order=data['Continent'].value_counts().index)
plt.title('User Distribution Across Continents')
plt.xticks(rotation=45)
plt.savefig('../docs/user_continent_dist.png')
plt.show()

# 2. Attraction types popularity
plt.figure(figsize=(10,6))
sns.countplot(data=data, x='AttractionType', order=data['AttractionType'].value_counts().index)
plt.title('Popularity of Attraction Types')
plt.xticks(rotation=45)
plt.savefig('../docs/attraction_type_popularity.png')
plt.show()

# 3. Rating distribution
plt.figure(figsize=(8,5))
sns.histplot(data['Rating'], bins=10, kde=True)
plt.title('Distribution of Ratings')
plt.savefig('../docs/rating_distribution.png')
plt.show()

# 4. Correlation heatmap
numeric_cols = ['VisitYear', 'VisitMonth', 'Rating', 'UserAvgRating']
corr = data[numeric_cols].corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('../docs/correlation_heatmap.png')
plt.show()

# 5. VisitMode vs Continent
plt.figure(figsize=(12,8))
sns.countplot(data=data, x='Continent', hue='VisitMode')
plt.title('Visit Mode by Continent')
plt.xticks(rotation=45)
plt.savefig('../docs/visit_mode_continent.png')
plt.show()

print("EDA completed. Plots saved in docs/")