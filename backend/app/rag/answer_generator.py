import os
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.app.rag.retriever import retrieve_documents



# Load environment variables
load_dotenv()


# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        raise ValueError("GOOGLE_API_KEY is not configured.")


# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0
)


# Generate answer using retrieved documents
def generate_answer(question):

    # Step 1: Retrieve relevant chunks
    results = retrieve_documents(question)

    if not results:
        return "No relevant information found in the documents."

    # Step 2: Combine retrieved chunks
    context = "\n\n".join(
        result["text"] for result in results
    )

    # Step 3: Create prompt
    prompt = f"""
    You are a helpful AI research assistant.

    Answer the user's question using only the provided context.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the provided document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Step 4: Send prompt to Gemini
    response = llm.invoke(prompt)

    # Step 5: Extract answer
    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            item["text"]
            for item in answer
            if isinstance(item, dict) and item.get("type") == "text"
        )

    return answer


# Run directly
if __name__ == "__main__":

    question = input("Enter your question: ")

    answer = generate_answer(question)

    print("\nGenerated Answer:\n")
    print(answer)
   