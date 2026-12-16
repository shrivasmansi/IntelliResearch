import streamlit as st
from sentence_transformers import SentenceTransformer


# Load embedding model only once
@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


# Initialize embedding model
model = load_embedding_model()


# Generate embeddings
def generate_embeddings(texts):

    embeddings = model.encode(texts)

    return embeddings


# Test embedding generation
if __name__ == "__main__":

    texts = [
        "Machine learning helps computers learn from data.",
        "Deep learning is a subset of machine learning.",
        "I love playing football."
    ]

    embeddings = generate_embeddings(texts)

    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape)
    print("\nFirst embedding:\n")
    print(embeddings[0])