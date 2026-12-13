import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


def load_vector_store(persist_directory: str = "db/chroma_db"):
    """Load the persisted ChromaDB vector store from disk."""
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"Vector store not found at '{persist_directory}'. Run ingestion_pipeline.py first."
        )

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )
    return vectorstore


def retrieve_documents(vectorstore, query: str, k: int = 3):
    """Retrieve the top-k most relevant document chunks for a query."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(query)

    print(f"User Query: {query}\n")
    print("--- Retrieved Context ---")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i} (Source: {doc.metadata.get('source', 'unknown')}):")
        print(f"{doc.page_content}\n")
        print("-" * 50)

    return relevant_docs


def generate_answer(query: str, relevant_docs):
    """Generate an answer using the retrieved documents as context."""
    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant. Answer the user's question based ONLY on "
                "the provided documents. If the answer is not in the documents, say "
                "'I don't have enough information to answer that based on the provided documents.'"
            )
        ),
        HumanMessage(
            content=f"Documents:\n{context}\n\nQuestion: {query}"
        ),
    ]

    model = ChatOpenAI(model="gpt-4o-mini")
    result = model.invoke(messages)
    return result.content


def main():
    # 1. Load existing vector store
    vectorstore = load_vector_store(persist_directory="db/chroma_db")

    # 2. Ask a question and retrieve relevant chunks
    query = "When was Google founded and who founded it?"
    relevant_docs = retrieve_documents(vectorstore, query, k=3)

    # 3. Generate final answer from retrieved context
    answer = generate_answer(query, relevant_docs)
    print("\n--- Generated Response ---")
    print(answer)


if __name__ == "__main__":
    main()
