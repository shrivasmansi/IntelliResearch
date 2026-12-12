from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.app.rag.document_loader import load_pdf


def split_documents(documents):

    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    # Split documents into smaller chunks
    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    # Load the sample PDF
    file_path = r"C:\Users\HP\Downloads\GenAI_RAG_Sample_Document.pdf"

    documents = load_pdf(file_path)

    # Split documents into chunks
    chunks = split_documents(documents)

    print("Total Pages:", len(documents))
    print("Total Chunks:", len(chunks))

    print("\nFirst Chunk:\n")
    print(chunks[0].page_content)

    print("\nChunk Metadata:\n")
    print(chunks[0].metadata)
