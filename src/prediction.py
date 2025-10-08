# ================================
# Import necessary libraries
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
import joblib
import warnings
warnings.filterwarnings('ignore')

# ================================
# Load dataset
# ================================
# Replace with your dataset file
df = pd.read_csv('df_copy_unique.csv')
print("Dataset loaded successfully ✅")
print("Shape:", df.shape)
print(df.head())

# ================================
# Handle missing values
# ================================
df = df.dropna()
print("After dropping missing values:", df.shape)

# ================================
# Encode categorical columns
# ================================
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ================================
# Split features and target
# ================================
X = df.drop('Transmission_Type', axis=1)  # change to your actual target column name
y = df['Transmission_Type']

# ================================
# Train-test split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Data split into training and testing sets.")

# ================================
# Scale the data
# ================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================================
# Handle class imbalance (optional)
# ================================
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)
print("After SMOTE:", X_train_res.shape)

# ================================
# Train model (XGBoost)
# ================================
xgb_model = xgb.XGBClassifier(
    eval_metric='mlogloss',
    use_label_encoder=False,
    random_state=42
)
xgb_model.fit(X_train_res, y_train_res)
print("✅ XGBoost model trained successfully")

# ================================
# Evaluate model
# ================================
y_pred = xgb_model.predict(X_test_scaled)
print("\nModel Evaluation Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ================================
# Save the model and scaler
# ================================
joblib.dump(xgb_model, 'xgb_vehicle_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved successfully 🎯")

# ================================
# Predict function (for new data)
# ================================
def predict_new_data(file_path):
    """
    Predict transmission type from a new CSV file using the saved model.
    """
    model = joblib.load('xgb_vehicle_model.pkl')
    scaler = joblib.load('scaler.pkl')

    new_data = pd.read_csv(file_path)
    for col in new_data.select_dtypes(include=['object']).columns:
        if col in label_encoders:
            le = label_encoders[col]
            new_data[col] = le.transform(new_data[col])
        else:
            print(f"⚠️ Warning: Unknown category in column '{col}' — check input file")

    new_scaled = scaler.transform(new_data)
    preds = model.predict(new_scaled)
    print("Predictions:", preds)
    return preds

# Example:
# predict_new_data('new_vehicle_data.csv')
