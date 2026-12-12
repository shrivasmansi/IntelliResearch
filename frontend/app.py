import streamlit as st
import requests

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
                response = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                st.success("Answer generated successfully!")

                st.subheader("Answer")
                st.write(result["answer"])

            except requests.exceptions.RequestException as e:
                st.error(f"API connection error: {e}")

    else:
        st.warning("Please enter a question.")