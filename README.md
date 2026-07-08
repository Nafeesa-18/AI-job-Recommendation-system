# 🎯 CareerLens — AI Job Recommendation System

An ML-powered career recommendation app built with **Streamlit**, **TF-IDF**, and **Logistic Regression**.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🧠 How It Works

| Step | Component | Details |
|------|-----------|---------|
| 1 | **Input** | User enters skills, education, interests |
| 2 | **Preprocessing** | Text is cleaned and combined into a single query string |
| 3 | **TF-IDF Vectorizer** | Converts text to a weighted numerical feature matrix |
| 4 | **Logistic Regression** | Predicts probability scores across 38 job roles |
| 5 | **Output** | Top-N ranked job recommendations with confidence scores |

## 📁 Structure

```
job_recommender/
├── app.py           # Main Streamlit application
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## 🎨 Features

- **38 job roles** across 12 career domains
- **TF-IDF** with bigrams for better skill matching
- **Multinomial Logistic Regression** for multi-class prediction
- **Quick-add buttons** for popular skills & interests
- **Confidence score bars** for each recommendation
- **Profile insights** summarizing matched domains
- Dark-theme UI with modern design

## 💡 Sample Inputs

**Data Science path:**
- Skills: `Python, pandas, SQL, machine learning, statistics`
- Interests: `analyzing data, research, finding patterns`
- Education: `Master's in Data Science / AI`

**Web Dev path:**
- Skills: `JavaScript, React, Node.js, CSS, TypeScript`
- Interests: `building products, UI design, user experience`
- Education: `Bachelor's in CS/Engineering`
