import joblib
import pandas as pd

# Load model and encoders
model = joblib.load("house_rent_model.pkl")
le_city = joblib.load("city_encoder.pkl")
le_furnish = joblib.load("furnish_encoder.pkl")

# User input
bhk = int(input("Enter BHK: "))
size = int(input("Enter Size (sqft): "))
city = input("Enter City: ")
furnish = input("Enter Furnishing Status (Unfurnished/Semi-Furnished/Furnished): ")
bathroom = int(input("Enter No. of Bathrooms: "))

# Encode categorical
city_code = le_city.transform([city])[0]
furnish_code = le_furnish.transform([furnish])[0]

# Prepare input
input_data = pd.DataFrame([[bhk, size, city_code, furnish_code, bathroom]],
                          columns=['BHK', 'Size', 'City', 'Furnishing Status', 'Bathroom'])

# Predict
predicted_rent = model.predict(input_data)[0]
print(f"\n💰 Predicted Rent: ₹{predicted_rent:.2f}")
