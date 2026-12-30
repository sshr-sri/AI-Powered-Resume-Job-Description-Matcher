# 📄 AI Resume & Job Description Matcher

An interactive Natural Language Processing (NLP) web application that evaluates how well a candidate's PDF resume aligns with a target job description.

## 🚀 Features
- **PDF Text Extraction:** Parses text directly from uploaded PDF resumes using `pypdf`.
- **NLP Vectorization:** Uses `scikit-learn`'s TF-IDF (Term Frequency-Inverse Document Frequency) vectorizer to weigh the importance of terms while filtering out common stop words.
- **Cosine Similarity Scoring:** Calculates a percentage match score between the resume and job description vectors.
- **Keyword Gap Analysis:** Identifies high-priority terms present in the job description that are missing from the resume.

## 🛠️ Tech Stack
- **Language:** Python
- **Frontend UI:** Streamlit
- **Machine Learning / NLP:** Scikit-Learn, Regular Expressions (`re`)
- **Document Parsing:** PyPDF

## 💻 How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd ai-resume-matcher
# AI-Powered-Resume-Job-Description-Matcher