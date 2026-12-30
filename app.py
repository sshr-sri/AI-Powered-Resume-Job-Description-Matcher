import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Page configuration
st.set_page_config(
    page_title="AI Resume & Job Matcher",
    page_icon="📄",
    layout="centered"
)

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_similarity(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2), vectorizer

def find_missing_keywords(resume_text, jd_text, vectorizer, top_n=12):
    jd_tfidf = vectorizer.transform([jd_text])
    feature_names = vectorizer.get_feature_names_out()
    scores = jd_tfidf.toarray()[0]
    
    # Rank job description terms by TF-IDF importance
    ranked_indices = scores.argsort()[::-1]
    resume_words = set(resume_text.split())
    
    missing = []
    for idx in ranked_indices:
        word = feature_names[idx]
        if scores[idx] > 0 and word not in resume_words and len(word) > 2:
            missing.append(word)
        if len(missing) >= top_n:
            break
    return missing

# UI Layout
st.title("📄 AI Resume & Job Description Matcher")
st.write("Upload your resume and paste a job description to analyze your match score and identify missing keywords using **TF-IDF & Cosine Similarity**.")

col1, col2 = st.columns(2)

with col1:
    uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

with col2:
    job_description = st.text_area("Paste Job Description", height=180, placeholder="Paste the target role requirements here...")

if st.button("Analyze Match", type="primary", use_container_width=True):
    if uploaded_resume is not None and job_description.strip() != "":
        with st.spinner("Analyzing text vectors..."):
            raw_resume = extract_text_from_pdf(uploaded_resume)
            clean_resume = clean_text(raw_resume)
            clean_jd = clean_text(job_description)

            if not clean_resume:
                st.error("Could not extract readable text from the PDF. Please ensure it is not a scanned image.")
            else:
                match_score, vectorizer = calculate_similarity(clean_resume, clean_jd)
                missing_keywords = find_missing_keywords(clean_resume, clean_jd, vectorizer)

                st.divider()
                st.subheader("📊 Match Results")
                
                # Display score
                st.metric(label="Resume-to-Job Similarity Score", value=f"{match_score}%")
                st.progress(min(int(match_score), 100))

                if match_score >= 70:
                    st.success("Strong match! Your resume aligns well with the key terms in this job description.")
                elif match_score >= 45:
                    st.warning("Moderate match. Consider incorporating the missing keywords below to strengthen your profile.")
                else:
                    st.info("Low match. Tailor your resume's skills and project descriptions closer to the job requirements.")

                # Display missing keywords
                st.subheader("🔍 High-Priority Missing Keywords")
                if missing_keywords:
                    st.write("These high-importance terms appear in the job description but were not found in your resume:")
                    st.markdown(" ".join([f"`{kw}`" for kw in missing_keywords]))
                else:
                    st.write("Great job—you covered all the top keywords from the job description!")
    else:
        st.warning("Please upload a PDF resume and paste a job description first.")
