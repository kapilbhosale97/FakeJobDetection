import streamlit as st
from model import predict_job
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Page config
st.set_page_config(
    page_title="Fake Job Posting Detection",
    page_icon="🕵️",
    layout="wide"
)

# ---------- SIDEBAR ----------
st.sidebar.title("📌 Project Info")
st.sidebar.markdown("""
**Project:** Fake Job Posting Detection  
**Domain:** Machine Learning / NLP  
**Algorithm:** TF-IDF + Logistic Regression  
**Developed by:** Final Year Student  
""")

st.sidebar.markdown("---")
st.sidebar.write("🔍 Detect fraudulent job postings easily")

# ---------- MAIN TITLE ----------
st.markdown(
    "<h1 style='text-align: center;'>🕵️ Fake Job Posting Detection System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center; color: grey;'>Identify whether a job post is Real or Fake using Machine Learning</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------- INPUT SECTION ----------
col1, col2 = st.columns([2, 1])

with col1:
    job_text = st.text_area(
        "📄 Enter Job Description",
        height=280,
        placeholder="Paste complete job description, requirements, benefits etc..."
    )

with col2:
    st.markdown("### ℹ️ Instructions")
    st.info("""
    • Paste full job details  
    • Click **Detect**  
    • System analyzes text patterns  
    • Result shown instantly  
    """)

# ---------- BUTTON ----------
st.markdown("")
center_col = st.columns([1, 1, 1])[1]
with center_col:
    detect = st.button("🚀 Detect Job Authenticity")

# ---------- RESULT ----------
if detect:
    if job_text.strip() == "":
        st.warning("⚠️ Please enter job description")
    else:
        result, confidence = predict_job(job_text)
        confidence = round(confidence * 100, 2)


        st.markdown("---")
        st.markdown("## 🔎 Detection Result")

        if result == 1:
            st.error("🚨 **FAKE JOB POSTING DETECTED**")
            st.markdown(
                "<p style='color:red;'>This job posting shows characteristics of fraudulent listings.</p>",
                unsafe_allow_html=True
            )
        else:
            st.success("✅ **REAL JOB POSTING**")
            st.markdown(
                "<p style='color:green;'>This job posting appears to be legitimate.</p>",
                unsafe_allow_html=True
            )
        st.write(f"**Confidence:** {confidence}%")
        st.progress(confidence / 100)
    

# ---------- FOOTER ----------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:grey;'>Final Year Project | Fake Job Detection using NLP & ML</p>",
    unsafe_allow_html=True
)
