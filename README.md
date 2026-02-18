# 🤖 AI Resume–Job Matching System

An AI-powered application that evaluates how well a resume matches a job description using Natural Language Processing (NLP) techniques.  
The system provides a match score, keyword-level explainability, missing skill analysis, and actionable resume improvement suggestions.

---

## 🔍 Features

- 📄 Upload resume in PDF format
- 📝 Paste any job description
- 📊 Resume–Job match score using TF-IDF & cosine similarity
- 🔑 Top matching keywords (explainable AI)
- ❌ Missing / weak skills identification
- ✍️ Resume enhancement suggestions
- 💻 Fully offline (no external APIs required)

---

## 🧠 How It Works

1. Extracts text from the uploaded PDF resume  
2. Cleans and preprocesses text  
3. Converts resume and job description into TF-IDF vectors  
4. Computes cosine similarity for alignment scoring  
5. Identifies overlapping and missing keywords  
6. Generates resume improvement suggestions  

This design emphasizes **explainable AI** rather than black-box predictions.

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit** – UI framework
- **Scikit-learn** – TF-IDF & similarity computation
- **NumPy**
- **PyPDF2** – PDF text extraction

---

## 🚀 Run Locally

```bash
git clone https://github.com/swathi7020/ai-resume-matcher.git
cd ai-resume-matcher
pip install -r requirements.txt
python -m streamlit run app.py
