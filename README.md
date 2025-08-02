# 🧠 University Student Mental Health Risk Predictor

This project is a simple machine learning web app that predicts the mental health risk level of university students based on their academic habits, sleep quality, and course of study.

## 💡 Project Idea

Mental health is an important issue among students, and I wanted to use machine learning to build something meaningful. This project uses a real dataset from Kaggle and applies basic classification models to predict if a student is at high risk or low risk based on their lifestyle and academic inputs.

## 📊 Dataset

- **Source**: [Kaggle – University Students Mental Health Dataset](https://www.kaggle.com/datasets/junnn0126/university-students-mental-health)
- The dataset includes features like sleep hours, study hours, CGPA, gender, and course.
- A target label (`risk_score`) is created based on the sum of stress, anxiety, and depression scores.

## 🛠️ Tech Stack

- Python (Pandas, NumPy, Scikit-learn)
- Streamlit (for frontend)
- Matplotlib & Seaborn (for EDA)
- Joblib (for model saving)
- GitHub + Streamlit Cloud (for deployment)

## 🚀 Model Training

Two models were trained:
- **Random Forest Classifier**
- **Logistic Regression**

Random Forest gave better performance and was saved using `joblib` for deployment.

## 🖥️ Streamlit App

You can test the app live here:  
👉 [Mental Health Risk Predictor](https://mental-health-app-appbeqvhwbzshf5t8fiky5e.streamlit.app/)

### What You Can Do in the App:
- Choose your course, gender, CGPA, sleep hours, and study time.
- Predict your risk level instantly.

## 📂 Project Structure

