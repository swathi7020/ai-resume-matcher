import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader

# ---------- Helper Functions ----------

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


def clean_text(text):
    return text.lower().replace(",", "").replace(".", "").replace("\n", " ")


def generate_cv_suggestion(matched_keywords, missing_keywords):
    suggestion = "Suggested CV Enhancement:\n\n"

    if matched_keywords:
        suggestion += (
            "• Demonstrated hands-on experience in "
            + ", ".join(matched_keywords[:5])
            + " through academic projects and applied work.\n"
        )

    if missing_keywords:
        suggestion += (
            "• Currently developing skills in "
            + ", ".join(missing_keywords[:5])
            + " to better align with industry requirements.\n"
        )
    else:
        suggestion += (
            "• Resume shows strong alignment with role requirements; "
            "further strengthening depth and impact is recommended.\n"
        )

    return suggestion


# ---------- Streamlit UI ----------

st.set_page_config(page_title="AI Resume Matcher", layout="centered")

st.title("🤖 AI Resume–Job Matching System")
st.caption(
    "Analyze resume alignment with job descriptions using NLP techniques "
    "and receive explainable insights."
)

resume_pdf = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_text = st.text_area("📝 Paste Job Description", height=200)

# ---------- Main Logic ----------

if st.button("🔍 Analyze Match"):

    if resume_pdf is None or job_text.strip() == "":
        st.warning("Please upload a resume and paste a job description.")
    else:
        # Extract & clean text
        resume_text = extract_text_from_pdf(resume_pdf)
        resume_clean = clean_text(resume_text)
        job_clean = clean_text(job_text)

        documents = [resume_clean, job_clean]

        # -------- TF-IDF Similarity --------
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(documents)

        similarity_score = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:2]
        )[0][0]

        st.subheader("📊 Resume–Job Match Score")
        st.metric("Match Percentage", f"{similarity_score * 100:.2f}%")

        # -------- Keyword Analysis --------
        feature_names = vectorizer.get_feature_names_out()
        tfidf_array = tfidf_matrix.toarray()

        resume_scores = tfidf_array[0]
        job_scores = tfidf_array[1]

        common_scores = resume_scores * job_scores
        top_indices = np.argsort(common_scores)[::-1][:10]

        matched_keywords = [
            feature_names[i]
            for i in top_indices if common_scores[i] > 0
        ]

        st.subheader("🔑 Top Matching Keywords")
        if matched_keywords:
            for word in matched_keywords:
                st.write("•", word)
        else:
            st.write("No strong keyword overlaps found.")

        # -------- Missing Skills --------
        resume_keywords = set(
            feature_names[i] for i in range(len(feature_names)) if resume_scores[i] > 0
        )
        job_keywords = set(
            feature_names[i] for i in range(len(feature_names)) if job_scores[i] > 0
        )

        missing_keywords = list(job_keywords - resume_keywords)

        st.subheader("❌ Missing / Weak Skills")
        if missing_keywords:
            for skill in missing_keywords[:10]:
                st.write("•", skill)
        else:
            st.write("No major skill gaps detected.")

        # -------- CV Suggestions --------
        st.subheader("✍️ AI-Style CV Enhancement Suggestions")
        st.write(generate_cv_suggestion(matched_keywords, missing_keywords))
