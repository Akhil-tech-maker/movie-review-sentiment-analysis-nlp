# 🎬 Movie Review Sentiment Analysis using NLP

An end-to-end Natural Language Processing (NLP) and Machine Learning project that classifies movie reviews as **Positive** or **Negative**. The project implements text preprocessing, TF-IDF feature extraction, Logistic Regression, and Naive Bayes models with interactive visualizations and real-time predictions through a Streamlit dashboard.

---

## 📌 Overview

Understanding customer opinions through reviews is essential for businesses and recommendation systems. This project analyzes movie reviews and automatically determines their sentiment using NLP techniques and machine learning algorithms.

The application provides data exploration, text preprocessing, model training, evaluation metrics, and real-time sentiment prediction in an interactive dashboard.

---

## ✨ Features

- Upload and analyze movie review datasets
- Perform Exploratory Data Analysis (EDA)
- Text preprocessing and cleaning
- Remove:
  - Stopwords
  - Punctuation
  - Numbers
  - HTML tags
  - URLs
  - Special characters
- Tokenization
- Stemming and Lemmatization
- Convert text into numerical features using TF-IDF
- Train multiple machine learning models:
  - Logistic Regression
  - Multinomial Naive Bayes
- Evaluate models using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC Score
- Generate confusion matrices and ROC curves
- Predict sentiment of new movie reviews in real time
- Batch prediction using CSV files
- Download predictions and reports
- Interactive Streamlit dashboard

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- WordCloud
- Streamlit
- Joblib
- OpenPyXL

---

## 🔄 Project Workflow

Movie Reviews Dataset  
↓  
Data Cleaning and Preprocessing  
↓  
Tokenization and Stopword Removal  
↓  
Stemming and Lemmatization  
↓  
TF-IDF Feature Extraction  
↓  
Train-Test Split  
↓  
Model Training  
↓  
Model Evaluation  
↓  
Real-Time Prediction  
↓  
Report Generation

---

## 📂 Dataset

Expected dataset format:

| review | sentiment |
|--------|-----------|
| This movie was amazing! | positive |
| The story was boring and slow. | negative |

Dataset columns:

- review
- sentiment

---

## 🧹 NLP Preprocessing Pipeline

The project performs:

1. Convert text to lowercase
2. Remove HTML tags
3. Remove URLs
4. Remove punctuation
5. Remove numbers
6. Remove stopwords
7. Tokenization
8. Stemming
9. Lemmatization
10. Generate cleaned text

---

## 🤖 Machine Learning Models

### Logistic Regression
- Fast and efficient linear classifier
- Performs well on TF-IDF features
- Provides probability predictions

### Multinomial Naive Bayes
- Suitable for text classification tasks
- Works efficiently on sparse text features
- Fast training and prediction

---

## 📊 Model Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

---

## 📈 Visualizations

The dashboard includes:

- Sentiment Distribution
- Positive vs Negative Pie Chart
- Review Length Distribution
- Word Clouds
- Top Positive Words
- Top Negative Words
- N-gram Analysis
- Confusion Matrix Heatmaps
- ROC Curves
- Metric Comparison Charts

---

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/your-username/movie-review-sentiment-analysis-nlp.git
cd movie-review-sentiment-analysis-nlp
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

## 📁 Project Structure

```text
movie-review-sentiment-analysis-nlp/
│
├── app.py
├── requirements.txt
├── README.md
├── data/
├── reports/
├── assets/
├── screenshots/
├── notebooks/
├── saved_models/
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   └── tfidf_vectorizer.pkl
├── src/
│   ├── data_handler.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── evaluation.py
│   ├── prediction.py
│   ├── visualization.py
│   ├── report_generator.py
│   └── utils.py
└── LICENSE
```

---

## 🎯 Real-Time Prediction Example

**Input Review:**

```
This movie was absolutely fantastic and beautifully directed.
```

**Prediction:**

```
Positive 😊
Confidence: 96.7%
```

---

## 📄 Results

- Successfully classified movie reviews into positive and negative sentiments.
- Achieved high prediction accuracy using TF-IDF and machine learning models.
- Generated interactive visualizations and model evaluation reports.
- Enabled real-time sentiment prediction and batch processing.

---

## 🔮 Future Improvements

- Multi-class sentiment analysis
- Deep learning models (LSTM, GRU, BERT)
- Support for multiple languages
- Explainable AI using SHAP and LIME
- Deploy using Docker and Cloud platforms
- Integration with live movie review APIs

---

## 📸 Screenshots

Add screenshots of:

- Dashboard Home Page
- Dataset Analysis
- Word Clouds
- Model Evaluation Dashboard
- Confusion Matrix
- Real-Time Prediction Page

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Akhil Parmar**  
Computer Engineering Student | Data Science and Machine Learning Enthusiast

Feel free to contribute, raise issues, and share feedback.
