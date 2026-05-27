import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv('../dataset/career_dataset.csv')

# Features
X = data[['creativity', 'leadership', 'stress', 'coding', 'communication']]

# Target
y = data['career']

# Train model
model = RandomForestClassifier()

model.fit(X, y)

# Save model
pickle.dump(model, open('career_model.pkl', 'wb'))

print("Model Trained Successfully!")