# commodity_price_predictor.py

"""
Commodity Price Predictor using Random Forest Regression
This script introduces a Random Forest model to predict future commodity prices. It also evaluates metrics, predictions,and visualizations including predicted vs actual prices.
Author: Edouard Biwoule
Date: 2/9/26
"""


 import pandas as  pd
import numpy  as np
from sklearn.model_selection  import train_test_split
from sklearn.ensemble import  RandomForestRegressor
from  sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.preprocessing import  MinMaxScaler
 import matplotlib.pyplot  as plt
 import seaborn as sns


#Replace 'commodity_data.csv' with your dataset

data = pd.read_csv("commodity_data.csv")


  #Convert 'Date' column to datetime

data['Date']=pd.to_datetime(data['Date'])

#missing values using forward fil

data.fillna(method='ffill',inplace=True)

#features and target
features = ['Open','High','Low','Close', 'Volume']
target = 'Close'
 X = data[features]
 y = data[target]

#Normalize features
scaler=MinMaxScaler()
X_scaled=scaler.fit_transform(X)

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

#Train Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100,max_depth=None,random_state=42)
rf_model.fit(X_train, y_train)


#predictions
y_pred = rf_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

 print("Model Performance on Test Data:\n")
print(f"Mean Absolute Error (MAE):{mae:.2f}USD")
print(f"Root Mean Squared Error (RMSE):{rmse:.2f}USD")
print(f"R^2 Score:{r2:.2f}\n")

#display predictions
print("Sample Predictions:")
for actual,predicted  in zip(y_test[:5], y_pred[:5]):
 print(f"Actual Price:{actual:.2f},Predicted Price:{predicted:.2f}")


# Visualizations
sns.set_style("whitegrid")

# 1.Predicted vs Prices
plt.figure(figsize=(12,6))
plt.plot(data['Date'].iloc[y_test.index],y_test,label='Actual Price',color='blue')
plt.plot(data['Date'].iloc[y_test.index],y_pred,label='Predicted Price',color='orange')
plt.title("Predicted vs. Actual Commodity Prices")
 plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig("predicted_vs_actual_prices.png")
 plt.show()

#2.feature Importance
importances=rf_model.feature_importances_
feature_names=features
plt.figure(figsize=(8,5))
 sns.barplot(x=importances,y=feature_names,palette="viridis")
plt.title("Feature Importance from Random Forest Model")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("feature_importance.png")
  plt.show()


#Forecast for Next 5 Days
last_row_scaled=X_scaled[-1].reshape(1,-1)
future_predictions =[]

   for i in range(5):
  predicted_price=rf_model.predict(last_row_scaled)[0]
  future_predictions.append(predicted_price)
  last_row_scaled[0][-1]=predicted_price  

future_dates = pd.date_range(start=data['Date'].iloc[-1] + pd.Timedelta(days=1),periods=5)
forecast_df=pd.DataFrame({"Date":future_dates,"Predicted Price (USD)": future_predictions})
print("\nForecast for the Next 5 Days:")
print(forecast_df.to_string(index=False))