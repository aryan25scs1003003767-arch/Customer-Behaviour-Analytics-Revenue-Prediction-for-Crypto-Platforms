# ==========================================
# Customer Behavior & Revenue Prediction
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# STEP 1: Load Dataset
# ------------------------------
df = pd.read_csv("btcusd_1-min_data.csv")

print("Dataset Loaded Successfully ✅")
print(df.head())

# ------------------------------
# STEP 2: Check Columns
# ------------------------------
print("\nColumns in dataset:")
print(df.columns)

# ------------------------------
# STEP 3: Convert Timestamp
# ------------------------------
# (IMPORTANT: Change name if different in your dataset)
df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='s')

# ------------------------------
# STEP 4: Data Cleaning
# ------------------------------
df = df.dropna()
df = df.drop_duplicates()

print("\nDataset Info:")
df.info()   # ✅ Correct usage (no print needed)

# ------------------------------
# STEP 5: Price Trend Graph
# ------------------------------
plt.figure(figsize=(10, 5))
plt.plot(df['Timestamp'], df['Close'], color='blue')
plt.title("Bitcoin Price Trend")
plt.xlabel("Time")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

# ------------------------------
# STEP 6: Volume Analysis
# ------------------------------
plt.figure(figsize=(10, 5))
plt.plot(df['Timestamp'], df['Volume'], color='orange')
plt.title("Trading Volume Over Time")
plt.xlabel("Time")
plt.ylabel("Volume")
plt.tight_layout()
plt.show()

# ------------------------------
# STEP 7: Correlation Heatmap
# ------------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(df[['Open', 'High', 'Low', 'Close', 'Volume']].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# ------------------------------
# STEP 8: Feature Engineering
# ------------------------------
df['Daily_Return'] = df['Close'].pct_change()
df['Moving_Avg'] = df['Close'].rolling(window=10).mean()

# ------------------------------
# STEP 9: Clustering (Segmentation)
# ------------------------------
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = df[['Close', 'Volume']].dropna()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42)
df.loc[data.index, 'Cluster'] = kmeans.fit_predict(scaled_data)

print("\nClustering Completed ✅")

# ------------------------------
# STEP 10: Revenue Prediction Model
# ------------------------------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df_model = df.dropna()

X = df_model[['Open', 'High', 'Low', 'Volume']]
y = df_model['Close']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ------------------------------
# STEP 11: Model Evaluation
# ------------------------------
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)
print("\nModel MSE:", mse)

# ------------------------------
# STEP 12: Prediction Graph
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.6, color='green')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.show()

# ------------------------------
# FINAL MESSAGE
# ------------------------------
print("\nProject Completed Successfully 🚀")