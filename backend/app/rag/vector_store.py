from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from backend.app.rag.embedding import generate_embeddings
from backend.app.rag.document_loader import load_pdf
from backend.app.rag.text_chunker import split_documents


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# PDF path
PDF_PATH = BASE_DIR / "GenAI_RAG_Sample_Document.pdf"

# Qdrant database path
DB_PATH = BASE_DIR / "vectorstore" / "qdrant_db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Initialize Qdrant
client = QdrantClient(path=str(DB_PATH))

COLLECTION_NAME = "research_documents"


# Create collection only if it does not exist
def create_collection():

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )

        print("Collection created successfully!")

    else:
        print("Collection already exists!")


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


# Initialize database automatically
def initialize_vector_store():

    if client.collection_exists(COLLECTION_NAME):
        print("Vector database already initialized!")
        return

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    documents = load_pdf(str(PDF_PATH))

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    create_collection()

    store_embeddings(chunks)


if __name__ == "__main__":

    try:
        initialize_vector_store()

    finally:
        client.close()