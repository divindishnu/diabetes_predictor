import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
# Import the RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load the dataset
df = pd.read_csv('diabetes.csv')

print("Generating data visualizations...")

# (Visualizations code remains the same)
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='viridis', fmt='.2f')
plt.title('Correlation Heatmap of Diabetes Data')
plt.savefig('correlation_heatmap.png')
plt.close()

df.hist(bins=15, figsize=(15, 10), layout=(3, 3))
plt.suptitle('Histograms of Diabetes Data Features')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('feature_histograms.png')
plt.close()

print("Visualizations saved.")

# --- Machine Learning Model Training ---
print("Training the Random Forest model...")

# Define features (X) and target (y)
y = df['Outcome']
X = df.drop(['Outcome', 'Pregnancies', 'SkinThickness'], axis=1)
y = df['Outcome']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Use RandomForestClassifier instead of LogisticRegression ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate and print accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Random Forest Model Accuracy: {accuracy:.2f}')

# Save the newly trained Random Forest model
joblib.dump(model, 'diabetes_model.pkl')

print("Random Forest model has been trained and saved as 'diabetes_model.pkl'")