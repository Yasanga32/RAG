import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# Connect to the persisted ChromaDB vector store
persist_directory = "db/chroma_db"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)

# Initialize LLM
model = ChatOpenAI(model="gpt-4o-mini")

# Store conversation history
chat_history = []


def ask_questions(user_question: str):
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: Make the question standalone using chat history (if any)
    if chat_history:
        messages = [
            SystemMessage(
                content=(
                    "Given the chat history, rewrite the new question to be standalone "
                    "and searchable. Just return the rewritten question."
                )
            ),
            *chat_history,
            HumanMessage(content=f"New question: {user_question}"),
        ]
        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question

    # Step 2: Find relevant documents from ChromaDB
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        lines = doc.page_content.split("\n")[:2]
        preview = "\n".join(lines)
        print(f"  Doc {i}: {preview}...")

    # Step 3: Build final prompt with retrieved documents and chat history
    combined_input = (
        f"Based on the following documents, please answer this question: {user_question}\n\n"
        "Documents:\n"
        + "\n".join(f"- {doc.page_content}" for doc in docs)
        + "\n\nPlease provide a clear, helpful answer using only the information from these documents. "
        "If you can't find the answer in the documents, say "
        "\"I don't have enough information to answer that question based on the provided documents.\""
    )

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that answers questions based on the "
                "provided documents and conversation history."
            )
        ),
        *chat_history,
        HumanMessage(content=combined_input),
    ]

    # Step 4: Get the answer from the LLM
    result = model.invoke(messages)
    answer = result.content

    # Step 5: Save this turn to chat history
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"\nAnswer: {answer}")
    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ").strip()

        if not question:
            continue

        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        ask_questions(question)


if __name__ == "__main__":
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"Vector store not found at '{persist_directory}'. Run ingestion_pipeline.py first."
        )
    start_chat()
