import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/chennai_house_price_sample.csv")

# Display Dataset
print(df.head())

# Check Dataset Shape
print("\nDataset Shape:")
print(df.shape)


# Separate Input Features and Target

X = df.drop("Price_INR", axis=1)
y = df["Price_INR"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# Categorical Encoding

X = pd.get_dummies(
    X,
    columns=["Location", "Property_Type"],
    dtype=int
)

print("\nEncoded Input Features:")
print(X.head())

print("\nNew Input Shape:")
print(X.shape)

from sklearn.preprocessing import StandardScaler

# Feature Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\nScaled Input Features:")
print(X_scaled.head())

print("\nScaled Shape:")
print(X_scaled.shape)



from sklearn.model_selection import train_test_split

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

from sklearn.linear_model import LinearRegression

# Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")


# Model Prediction

y_pred = model.predict(X_test)

print("\nActual House Prices:")
print(y_test.head())

print("\nPredicted House Prices:")
print(y_pred[:5])


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Model Evaluation

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
print("Accuracy:", r2 * 100, "%")


import joblib

# Save Model and Scaler

joblib.dump(model, "models/house_price_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and Scaler Saved Successfully!")