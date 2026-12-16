from backend.app.rag.embedding import generate_embeddings
from backend.app.rag.vector_store import (
    COLLECTION_NAME,
    client,
    initialize_vector_store
)


# Retrieve relevant documents
def retrieve_documents(query, k=3):

    # Initialize database if necessary
    initialize_vector_store()

    # Convert question into embedding
    query_embedding = generate_embeddings([query])[0]

    # Search in Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=k,
        with_payload=True
    ).points

    # Extract retrieved information
    retrieved_chunks = []

    for result in results:
        retrieved_chunks.append({
            "text": result.payload["text"],
            "metadata": result.payload["metadata"],
            "score": result.score
        })

    return retrieved_chunks


# Run directly
if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    print("\nRetrieved Results:\n")

    for index, result in enumerate(results):

        print(f"\nResult {index + 1}")
        print("Similarity Score:", result["score"])
        print("Text:", result["text"])
        print("Metadata:", result["metadata"])