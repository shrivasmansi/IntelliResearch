import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Import RAG answer generator
from backend.app.rag.answer_generator import generate_answer


# Page configuration
st.set_page_config(
    page_title="IntelliResearch",
    page_icon="🔬",
    layout="centered"
)


# Application title
st.title("🔬 IntelliResearch")
st.subheader("AI-Powered Research Assistant")

st.write(
    "Ask questions about your research documents "
    "and get AI-generated answers using RAG."
)

st.divider()


# User input
question = st.text_input(
    "Enter your question:",
    placeholder="What is Machine Learning?"
)


# Ask button
if st.button("Ask Question"):

    if question.strip():

        with st.spinner("Researching your question..."):

            try:
                answer = generate_answer(question)

                st.success("Answer generated successfully!")

                st.subheader("Answer")
                st.write(answer)

            except Exception as e:

                st.error(f"Error generating answer: {e}")

    else:

        st.warning("Please enter your question.")


st.divider()

st.caption("Powered by RAG, Qdrant, Sentence Transformers and Gemini AI.")