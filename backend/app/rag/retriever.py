from qdrant_client import QdrantClient
from backend.app.rag.embedding import generate_embeddings


COLLECTION_NAME = "research_documents"


# Retrieve relevant documents
def retrieve_documents(query, k=3):

    client = QdrantClient(path="vectorstore/qdrant_db")

    try:
        # Step 1: Convert question into embedding
        query_embedding = generate_embeddings([query])[0]

        # Step 2: Search in Qdrant
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding.tolist(),
            limit=k,
            with_payload=True
        ).points

        # Step 3: Extract retrieved information
        retrieved_chunks = []

        for result in results:
            retrieved_chunks.append({
                "text": result.payload["text"],
                "metadata": result.payload["metadata"],
                "score": result.score
            })

        return retrieved_chunks

    finally:
        # Always close Qdrant client
        client.close()


# Run this file directly
if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    print("\nRetrieved Results:\n")

    for index, result in enumerate(results):

        print(f"\nResult {index + 1}")
        print("Similarity Score:", result["score"])
        print("Text:", result["text"])
        print("Metadata:", result["metadata"])