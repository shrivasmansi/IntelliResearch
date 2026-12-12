from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from backend.app.rag.embedding import generate_embeddings
from backend.app.rag.document_loader import load_pdf
from backend.app.rag.text_chunker import split_documents


# Initialize Qdrant
client = QdrantClient(path="vectorstore/qdrant_db")

COLLECTION_NAME = "research_documents"


# Create collection
def create_collection():

    # Delete old collection if it exists
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )

    print("Collection created successfully!")


# Store embeddings
def store_embeddings(chunks):

    texts = [chunk.page_content for chunk in chunks]

    embeddings = generate_embeddings(texts)

    points = []

    for index, chunk in enumerate(chunks):

        point = PointStruct(
            id=index,
            vector=embeddings[index].tolist(),
            payload={
                "text": chunk.page_content,
                "metadata": chunk.metadata
            }
        )

        points.append(point)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("Embeddings stored successfully!")
    print("Total vectors stored:", len(points))


if __name__ == "__main__":

    # Load PDF
    file_path = r"C:\Users\HP\Downloads\GenAI_RAG_Sample_Document.pdf"

    documents = load_pdf(file_path)

    # Split into chunks
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Create collection
    create_collection()

    # Generate and store embeddings
    store_embeddings(chunks)

    client.close()