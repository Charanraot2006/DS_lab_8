# ===============================================
#   KNN Classification on Weight-Height Dataset
# ===============================================

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load dataset
df = pd.read_csv("weight-height.csv")
print("✅ Dataset Loaded Successfully!\n")
print(df.head())

# Step 3: Basic info
print("\nMissing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)

# Step 4: Encode Gender column (Male=1, Female=0)
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# Step 5: Split into features (X) and target (y)
X = df[['Height', 'Weight']]
y = df['Gender']

# Step 6: Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)

# Step 7: Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 8: Train KNN Classifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Step 9: Make predictions
y_pred = knn.predict(X_test_scaled)

# Step 10: Evaluate model
print("\n✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 11: Visualize decision boundaries
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Height', y='Weight', hue='Gender',
                data=df, palette='coolwarm')
plt.title("Height vs Weight by Gender")
plt.show()

# Step 12: Try prediction
sample = np.array([[70, 165]])   # Example: Height=70 inches, Weight=165 lbs
sample_scaled = scaler.transform(sample)
prediction = knn.predict(sample_scaled)
print("\n🧩 Prediction for Height=70, Weight=165:",
      le.inverse_transform(prediction)[0])
