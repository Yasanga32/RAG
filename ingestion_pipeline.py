import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


def load_documents(docs_path: str):

    print(f"loading documents from {docs_path}")
    #check if docs directory exist
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Directory not found: {docs_path}")
    
    #load all the documents from docs directory
    loader = DirectoryLoader(
        docs_path, 
        glob='*.txt', #we telling only look txt files of docs folder
        loader_cls=TextLoader, #we telling to use TextLoader to load the documents
        loader_kwargs={"encoding": "utf-8"},
        )

    documents = loader.load()

    if len(documents) == 0:
        raise ValueError("No documents found in the specified directory")

    for i, doc in enumerate(documents):
        print(f"Document {i+1}: {doc}")
        print(" Source: ",doc.metadata['source'])
        print(" Content length:{len(doc.page_content)}")
        print(" Content: ",doc.page_content)
        print("----------------")

    return documents


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Split documents into smaller chunks with overlap."""
    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:\n{chunk.page_content}")
            print("-" * 50)

        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks


def create_vector_store(chunks, persist_directory: str = "db/chroma_db"):
    """Create and persist a ChromaDB vector store."""
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print("--- Finished creating vector store ---")
    print(f"Vector store created and saved to {persist_directory}")

    return vectorstore


def main():
    print("main function")

    # 1. Loading the documents
    documents = load_documents(docs_path="docs")

    # 2. Chunking the documents
    chunks = split_documents(documents)

    # 3. Embedding and storing in vector DB
    vectorstore = create_vector_store(chunks)



if __name__ == "__main__":
    main()