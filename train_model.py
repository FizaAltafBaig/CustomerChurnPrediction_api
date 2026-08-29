import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# 1. Generate Data with Stronger Relationships
np.random.seed(42)
n_samples = 1500  # Increased sample size for better generalization

tenure = np.random.randint(1, 72, size=n_samples)
monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)
total_charges = tenure * monthly_charges + np.random.normal(0, 30, size=n_samples)
total_charges = np.maximum(total_charges, monthly_charges)
contract_type = np.random.choice([0, 1, 2], size=n_samples, p=[0.5, 0.3, 0.2])

# Ground truth probability mapping
churn_score = (monthly_charges * 0.04) - (tenure * 0.06) - (contract_type * 1.2)
churn_prob = 1 / (1 + np.exp(-churn_score))
churn = (churn_prob > 0.5).astype(int)

# Create DataFrame
df = pd.DataFrame({
    'tenure': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'contract_type': contract_type,
    'churn': churn
})

# 2. Feature Engineering (New Engineered Features)
df['avg_monthly_spend'] = df['total_charges'] / (df['tenure'] + 1e-5)
df['is_month_to_month'] = (df['contract_type'] == 0).astype(int)

# 3. Define Features (X) & Target (y)
X = df[['tenure', 'monthly_charges', 'total_charges', 'contract_type', 'avg_monthly_spend', 'is_month_to_month']]
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model Training with Hyperparameters & Class Balance
model = RandomForestClassifier(
    n_estimators=200,      # More trees for stability
    max_depth=8,           # Prevents overfitting
    min_samples_split=5,   # Requires 5 samples to split a node
    class_weight='balanced', # Handles class imbalance
    random_state=42
)
model.fit(X_train_scaled, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print("--- Improved Model Performance ---")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

# 7. Save Model & Scaler
joblib.dump(model, "churn_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("\n✅ Saved improved churn_model.joblib and scaler.joblib successfully!")
