from sentence_transformers import SentenceTransformer


# Initialize embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(texts):

    embeddings = model.encode(texts)

    return embeddings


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
    