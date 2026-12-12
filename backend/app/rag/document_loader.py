from langchain_community.document_loaders import PyPDFLoader

def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents


if __name__ == "__main__":

    file_path = "GenAI_RAG_Sample_Document.pdf"

    documents = load_pdf(file_path)

    print("Total Pages:", len(documents))

    print("\nFirst Page Content:\n")
    print(documents[0].page_content)

    print("\nMetadata:\n")
    print(documents[0].metadata)