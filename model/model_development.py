import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib
import os

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

print("="*60)
print("BREAST CANCER PREDICTION MODEL DEVELOPMENT")
print("Educational Purpose Only - Not for Medical Use")
print("="*60)

# Step 1: Load the dataset
print("\n[1] Loading Breast Cancer Wisconsin Dataset...")
data = load_breast_cancer()

# Create DataFrame for easier manipulation
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target

print(f"Dataset loaded successfully!")
print(f"Total samples: {len(df)}")
print(f"Features available: {len(data.feature_names)}")

# Step 2: Select exactly 5 features
print("\n[2] Selecting 5 features for the model...")
selected_features = [
    'mean radius',
    'mean texture', 
    'mean perimeter',
    'mean area',
    'mean smoothness'
]

X = df[selected_features]
y = df['diagnosis']

print("Selected features:")
for i, feature in enumerate(selected_features, 1):
    print(f"   {i}. {feature}")

# Step 3: Check for missing values
print("\n[3] Checking for missing values...")
missing_values = X.isnull().sum().sum()
print(f"Missing values found: {missing_values}")

if missing_values > 0:
    print("Handling missing values by filling with mean...")
    X = X.fillna(X.mean())
else:
    print("No missing values detected. Data is clean!")

# Step 4: Encode target variable
print("\n[4] Encoding target variable...")
print(f"   0 = Malignant (Cancer)")
print(f"   1 = Benign (Not Cancer)")
print(f"Distribution: Malignant={sum(y==0)}, Benign={sum(y==1)}")

# Step 5: Split the data
print("\n[5] Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Step 6: Feature Scaling (Mandatory)
print("\n[6] Scaling features using StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Feature scaling completed!")

# Step 7: Train the model
print("\n[7] Training Logistic Regression model...")
model = LogisticRegression(random_state=42, max_iter=10000)
model.fit(X_train_scaled, y_train)
print("Model training completed!")

# Step 8: Make predictions
print("\n[8] Making predictions on test set...")
y_pred = model.predict(X_test_scaled)

# Step 9: Evaluate the model
print("\n[9] Model Evaluation Results:")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

print("\n" + "="*60)
print("Detailed Classification Report:")
print("="*60)
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"True Negatives (Malignant correctly identified): {cm[0][0]}")
print(f"False Positives (Benign incorrectly as Malignant): {cm[0][1]}")
print(f"False Negatives (Malignant incorrectly as Benign): {cm[1][0]}")
print(f"True Positives (Benign correctly identified): {cm[1][1]}")

# Step 10: Save the model and scaler
print("\n[10] Saving the trained model and scaler...")
model_data = {
    'model': model,
    'scaler': scaler,
    'feature_names': selected_features
}

joblib.dump(model_data, 'model/breast_cancer_model.pkl')
print("Model saved as 'model/breast_cancer_model.pkl'")

# Step 11: Demonstrate loading and prediction
print("\n[11] Demonstrating model loading and prediction...")
loaded_data = joblib.load('model/breast_cancer_model.pkl')
loaded_model = loaded_data['model']
loaded_scaler = loaded_data['scaler']
loaded_features = loaded_data['feature_names']

print("Model loaded successfully!")
print(f"Features in saved model: {loaded_features}")

# Make a sample prediction using first test sample
sample_input = X_test.iloc[0:1]
sample_scaled = loaded_scaler.transform(sample_input)
sample_prediction = loaded_model.predict(sample_scaled)[0]
sample_proba = loaded_model.predict_proba(sample_scaled)[0]

print("\nSample Prediction Test:")
print(f"Input values: {sample_input.values[0]}")
print(f"Prediction: {'Benign' if sample_prediction == 1 else 'Malignant'}")
print(f"Confidence: Malignant={sample_proba[0]:.2%}, Benign={sample_proba[1]:.2%}")
print(f"Actual: {'Benign' if y_test.iloc[0] == 1 else 'Malignant'}")

print("\n" + "="*60)
print("MODEL DEVELOPMENT COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nNext steps:")
print("1. The model has been saved to 'model/breast_cancer_model.pkl'")
print("2. You can now run 'app.py' to start the web application")
print("3. Run: python app.py")
print("="*60)
