import io
import os
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="AI Resume Assistant", page_icon="📄", layout="wide")


def get_groq_api_key() -> str:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    env_key = os.getenv("GROQ_API_KEY", "")
    if env_key:
        return env_key
    return st.session_state.get("sidebar_groq_key", "")


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()

    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()

    return raw_bytes.decode("utf-8", errors="ignore").strip()


def run_groq(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return completion.choices[0].message.content or ""


st.title("📄 AI Resume Assistant")
st.caption("Powered by Streamlit + Groq")

with st.sidebar:
    st.header("Configuration")
    model = st.selectbox(
        "Groq Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
        index=0,
    )
    if "GROQ_API_KEY" not in st.secrets and not os.getenv("GROQ_API_KEY"):
        st.text_input(
            "Groq API Key (local fallback)",
            type="password",
            key="sidebar_groq_key",
            help="For deployment, add GROQ_API_KEY in Streamlit Cloud Secrets instead.",
        )

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Your Resume")
    uploaded = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    resume_text = extract_text(uploaded) if uploaded else ""
    resume_text = st.text_area(
        "Or paste / edit resume text",
        value=resume_text,
        height=280,
        placeholder="Paste your resume here...",
    )

with col2:
    st.subheader("2. Target Job Description")
    job_desc = st.text_area(
        "Paste the job description",
        height=342,
        placeholder="Paste the role requirements, responsibilities, and skills...",
    )

task = st.radio(
    "Choose an action",
    ["ATS Match & Gap Analysis", "Rewrite Resume Bullets", "Generate Cover Letter"],
    horizontal=True,
)

if st.button("Run Assistant", type="primary"):
    api_key = get_groq_api_key()
    if not api_key:
        st.error("Missing GROQ_API_KEY. Add it to Streamlit Secrets or the sidebar.")
        st.stop()
    if not resume_text.strip():
        st.warning("Please upload or paste your resume first.")
        st.stop()

    prompts = {
        "ATS Match & Gap Analysis": (
            "You are a concise technical recruiter and ATS evaluator. Only cite skills or facts present in the resume.",
            f"Compare this resume against the job description.\n\nRESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_desc}\n\nReturn:\n1. Estimated match score & rationale\n2. Matched keywords/skills\n3. Missing keywords/gaps\n4. Top 5 concrete improvements",
        ),
        "Rewrite Resume Bullets": (
            "You are an expert resume editor. Strengthen impact and clarity without fabricating metrics or experience.",
            f"Rewrite the experience bullets in this resume to better align with the job description.\n\nRESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_desc}",
        ),
        "Generate Cover Letter": (
            "You are a career coach writing crisp, grounded cover letters. Do not invent employers, degrees, or metrics.",
            f"Write a concise, tailored cover letter (under 350 words) based on this resume and job description.\n\nRESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_desc}",
        ),
    }

    system_prompt, user_prompt = prompts[task]
    with st.spinner("Analyzing with Groq..."):
        try:
            output = run_groq(api_key, model, system_prompt, user_prompt)
            st.markdown("### Result")
            st.markdown(output)
            st.download_button(
                "Download Result (.md)",
                data=output,
                file_name="resume_assistant_output.md",
                mime="text/markdown",
            )
        except Exception as exc:
            st.error(f"Groq request failed: {exc}")
