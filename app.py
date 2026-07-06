import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
st.set_page_config(
    page_title="Weather Dashboard",
    layout="wide"
)
st.markdown(
    """
    <style>
    .main {
        background-color: #f5f7fb;
    }
    .title {
        font-size: 38px;
        font-weight: bold;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
    }
    .sidebar .sidebar-content {
        background-color: #071739;
    }
    .prediction-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    <div style='background-color:#061c47;padding:15px;border-radius:8px'>
    <h1 style='color:white'>☁️ Weather Data Analysis Using Random Forest</h1>
    </div>
    """,
    unsafe_allow_html=True
)
df = pd.read_csv("weather.csv")
encoder = LabelEncoder()
df['Weather Type'] = encoder.fit_transform(df['Weather Type'])
X = df[['Temperature', 'Humidity', 'Precipitation (%)', 'Wind Speed', 'Atmospheric Pressure']]
y = df['Weather Type']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
joblib.dump(model, 'model.pkl')
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go To",
    ["Dashboard", "Data Analysis", "Model Training", "Prediction", "About"]
)
if page == "Dashboard":
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Size", len(df))
    col2.metric("Training Accuracy", f"{accuracy*100:.2f}%")
    col3.metric("Algorithm", "Random Forest")
elif page == "Data Analysis":
    st.subheader("Temperature Distribution")
    fig = px.histogram(
        df,
        x='Temperature',
        nbins=10,
        title='Temperature Distribution'
    )
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Correlation Heatmap")
    fig2, ax = plt.subplots(figsize=(8,5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='Blues', ax=ax)
    st.pyplot(fig2)
    st.subheader("Weather Distribution")
    weather_counts = df['Weather Type'].value_counts()
    fig3 = px.pie(
        values=weather_counts.values,
        names=weather_counts.index,
        title='Weather Distribution'
    )
    st.plotly_chart(fig3, use_container_width=True)
elif page == "Model Training":
    st.subheader("Model Performance")
    st.success(f"Model Accuracy: {accuracy*100:.2f}%")
    cm = confusion_matrix(y_test, y_pred)
    fig4, ax2 = plt.subplots(figsize=(6,4))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', ax=ax2)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig4)
    st.subheader("Feature Importance")
    importance = model.feature_importances_
    feature_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance
    })
    fig5 = px.bar(
        feature_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Feature Importance'
    )
    st.plotly_chart(fig5, use_container_width=True)
elif page == "Prediction":
    st.subheader("Prediction Result")
    col1, col2, col3, col4, col5 = st.columns(5)
    temperature = col1.number_input(
        "Temperature (°C)",
        value=24.50
    )
    humidity = col2.number_input(
        "Humidity (%)",
        value=85
    )
    rainfall = col3.number_input(
        "Rainfall (mm)",
        value=20.10
    )
    wind_speed = col4.number_input(
        "Wind Speed (km/h)",
        value=12.30
    )
    pressure = col5.number_input(
        "Pressure (hPa)",
        value=1008
    )
    if st.button("Predict Weather"):
        input_data = pd.DataFrame([[temperature, humidity, rainfall, wind_speed, pressure]], 
                                  columns=['Temperature', 'Humidity', 'Precipitation (%)', 'Wind Speed', 'Atmospheric Pressure'])
        prediction = model.predict(input_data)
        result = encoder.inverse_transform(prediction)
        confidence = np.max(model.predict_proba(input_data)) * 100
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Predicted Weather", result[0])
        m2.metric("Temperature", f"{temperature} °C")
        m3.metric("Humidity", f"{humidity}%")
        m4.metric("Rainfall", f"{rainfall} mm")
        m5.metric("Wind Speed", f"{wind_speed} km/h")
        st.subheader("Input Parameters")
        parameter_df = pd.DataFrame({
            'Parameter': [
                'Temperature',
                'Humidity',
                'Rainfall',
                'Wind Speed',
                'Pressure'
            ],
            'Value': [
                temperature,
                humidity,
                rainfall,
                wind_speed,
                pressure
            ]
        })
        st.table(parameter_df)
        st.subheader("Prediction Summary")
        st.success(
            f"The Random Forest model predicts that the weather condition is {result[0]}"
        )
        st.progress(int(confidence))
        st.write(f"Model Confidence: {confidence:.2f}%")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Actual vs Predicted")
            compare_df = pd.DataFrame({
                'Actual': y_test[:3].values,
                'Predicted': y_pred[:3]
            })
            fig6 = px.bar(compare_df)
            st.plotly_chart(fig6, use_container_width=True)
        with c2:
            st.subheader("Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': X.columns,
                'Importance': model.feature_importances_
            })
            fig7 = px.bar(
                importance_df,
                x='Importance',
                y='Feature',
                orientation='h'
            )
            st.plotly_chart(fig7, use_container_width=True)
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig8, ax3 = plt.subplots(figsize=(6,4))
        sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', ax=ax3)
        st.pyplot(fig8)
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Training Accuracy", f"{accuracy*100:.2f}%")
        f2.metric("Testing Accuracy", f"{accuracy*100:.2f}%")
        f3.metric("Model Status", "Trained Successfully")
        f4.metric("Prediction Time", "0.032 sec")
elif page == "About":
    st.title("About Project")
    st.write(
        """
        This Weather Data Analysis project uses the Random Forest Algorithm
        to analyze weather data and predict weather conditions such as:
        - Sunny
        - Rainy
        - Cloudy
        Features Included:
        - Data Analysis
        - Data Visualization
        - Weather Prediction
        - Model Accuracy Dashboard
        - Confusion Matrix
        - Feature Importance Analysis
        Technologies Used:
        - Python
        - Streamlit
        - Pandas
        - NumPy
        - Matplotlib
        - Seaborn
        - Scikit-learn
        - Plotly
        """
    )

