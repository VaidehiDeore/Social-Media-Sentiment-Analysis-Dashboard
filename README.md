# 📊 Social Media Sentiment Analysis Dashboard

An industry-oriented **NLP + Machine Learning powered dashboard** that analyzes social media comments and classifies them into **Positive, Negative, or Neutral sentiments**.

Built using **Python, Scikit-learn, and Streamlit**, this project simulates how companies analyze public opinion and customer feedback in real time.

---

## 🚀 Project Overview

This project replicates a real-world **Social Media Analytics System** used by companies to:

* understand customer emotions
* monitor complaints and feedback
* track brand reputation
* analyze product reviews
* evaluate marketing campaigns

The system processes social media comments using **Natural Language Processing (NLP)** and displays insights through an **interactive dashboard**.

---

## 🎯 Problem Statement

Organizations receive thousands of comments daily across platforms like Twitter, Instagram, and YouTube.

Manual analysis is:

* slow ❌
* inefficient ❌
* error-prone ❌

This project automates the process using Machine Learning to:

* classify sentiments
* visualize insights
* assist decision-making

---

## 🏢 Industry Relevance

Used by companies like:

* Amazon
* Flipkart
* Zomato
* Swiggy
* Netflix
* Banks & Startups

Applications:

* customer experience monitoring
* complaint detection
* product feedback analysis
* marketing performance tracking
* brand sentiment analysis

---

## 🧠 Tech Stack

| Category           | Tools                                           |
| ------------------ | ----------------------------------------------- |
| Programming        | Python                                          |
| Data Handling      | Pandas, NumPy                                   |
| NLP                | NLTK, Regex                                     |
| Feature Extraction | TF-IDF                                          |
| ML Models          | Logistic Regression, Naive Bayes, Random Forest |
| Visualization      | Plotly, Matplotlib, Seaborn                     |
| Dashboard          | Streamlit                                       |
| Model Saving       | Joblib                                          |

---

## 🏗️ Architecture

```
Social Media CSV Data
        ↓
Text Cleaning
        ↓
NLP Preprocessing
        ↓
TF-IDF Feature Extraction
        ↓
ML Model Training
        ↓
Sentiment Prediction
        ↓
Streamlit Dashboard
        ↓
Business Insights
```

---

## 🧪 How Simulation Works

Since real API access is not used, this project uses **synthetic social media data**.

Dataset includes:

* comments
* platforms (Twitter, Instagram, etc.)
* brands
* dates
* likes and shares
* sentiment labels

### Workflow:

1. Generate synthetic comments
2. Clean text
3. Apply NLP preprocessing
4. Convert text to TF-IDF
5. Train ML model
6. Predict sentiment
7. Visualize in dashboard

---

## 📁 Folder Structure

```
Social-Media-Sentiment-Analysis-Dashboard/
│
├── app/
├── data/
├── src/
├── models/
├── outputs/
├── images/
├── docs/
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### Clone Repository

```
git clone https://github.com/YOUR_USERNAME/Social-Media-Sentiment-Analysis-Dashboard.git
cd Social-Media-Sentiment-Analysis-Dashboard
```

### Create Virtual Environment

Windows:

```
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run Project

### Run Full Pipeline

```
python main.py
```

### Train With TweetClaw Exports

Convert a reviewed TweetClaw CSV, JSON, JSONL, or NDJSON export into the
project's training schema, then run the normal pipeline:

```
python tweetclaw_to_comments_csv.py exports/tweetclaw.json --brand DemoBrand
python main.py
```

The converter writes `data/raw/social_media_comments.csv` with the existing
`comment_id,date,platform,brand,comment,likes,shares,sentiment` columns. Rows
without text or a usable sentiment label are skipped unless you intentionally
set `--default-sentiment Neutral`.

### Test Prediction

```
python -m src.prediction
```

Sample Output:

```
Predicted Sentiment: Negative
```

### Launch Dashboard

```
streamlit run app/app.py
```

Open in browser:

```
http://localhost:8501
```

---

## 📊 Dashboard Features

* KPI cards
* Sentiment charts
* Platform analysis
* Brand analysis
* Trend graph
* Business insights
* CSV upload
* Single comment prediction
* Download results

---

## 📸 Screenshots

![Dashboard](images/dashboard_home.png)
![Overview](images/sentiment_overview.png)
![Platform](images/platform_brand_analysis.png)
![Trend](images/sentiment_trend.png)
![Insights](images/business_insights.png)
![Comments](images/top_comments.png)
![Analysis](images/analyzed_comments.png)

---

## 📈 Model Results

* TF-IDF + Logistic Regression
* High accuracy
* Confusion matrix
* Classification report

---

## 💡 Key Insights

* Customer sentiment distribution
* Platform-wise feedback
* Brand comparison
* Complaint detection
* Trend analysis

---

## 📚 Key Learnings

* NLP preprocessing
* TF-IDF feature extraction
* ML model training
* Streamlit dashboard creation
* Data visualization
* GitHub project structuring

---

## 🔮 Future Improvements

* API integration
* Deep learning (BERT)
* Cloud deployment
* Real-time analytics
* Multilingual support

---

## 👩‍💻 Author

**Vaidehi Deore**
Data Science | Machine Learning | NLP

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub 🚀
