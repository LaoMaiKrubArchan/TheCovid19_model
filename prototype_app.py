import streamlit as st
import pandas as pd
import mysql.connector
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# เชื่อม MySQL
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="1234",
    database="covid_staging"
)

query = "SELECT * FROM prediction_us"
df = pd.read_sql(query, conn)

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

daily = df.groupby('date')['cases'].sum().reset_index()
daily['day_number'] = (daily['date'] - daily['date'].min()).dt.days

X = daily[['day_number']]
y = daily['cases']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)

st.title("COVID-19 Situation Prediction Model")

st.subheader("Model Performance")
st.write("R² Score:", r2)

st.subheader("Actual vs Predicted")

fig, ax = plt.subplots(figsize=(10,5))
ax.plot(daily['date'], daily['cases'], label="Actual")
ax.plot(daily['date'].iloc[-len(y_test):], y_pred, label="Predicted")
ax.legend()

st.pyplot(fig)
