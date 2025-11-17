import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import shap

df = pd.read_csv('data/churn_data.csv')
le = LabelEncoder()
df_encoded = df.apply(lambda col: le.fit_transform(col) if col.dtype=='object' else col)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = XGBClassifier()
model.fit(X_train, y_train)

print("Model training complete.")
