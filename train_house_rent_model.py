import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# ----------------------------
# 1. Load dataset
# ----------------------------
data = pd.read_csv("House_Rent_Dataset.csv")
print("✅ Columns found:", list(data.columns))

# ----------------------------
# 2. Select useful columns
# ----------------------------
data = data[['BHK', 'Size', 'City', 'Furnishing Status', 'Bathroom', 'Rent']]

# ----------------------------
# 3. Encode categorical columns
# ----------------------------
le_city = LabelEncoder()
le_furnish = LabelEncoder()

data['City'] = le_city.fit_transform(data['City'])
data['Furnishing Status'] = le_furnish.fit_transform(data['Furnishing Status'])

# ----------------------------
# 4. Split data
# ----------------------------
X = data[['BHK', 'Size', 'City', 'Furnishing Status', 'Bathroom']]
y = data['Rent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# 5. Train model
# ----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------
# 6. Evaluate model
# ----------------------------
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)
print(f"🎯 Model Accuracy (R² Score): {score*100:.2f}%")

# ----------------------------
# 7. Save model and encoders
# ----------------------------
joblib.dump(model, "house_rent_model.pkl")
joblib.dump(le_city, "city_encoder.pkl")
joblib.dump(le_furnish, "furnish_encoder.pkl")

print("✅ Model and encoders saved successfully!")

