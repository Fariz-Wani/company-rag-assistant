from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),  # from console.groq.com
    base_url="https://api.groq.com/openai/v1",
)

loader = TextLoader(
    "data/companyPolicies.txt",
    encoding="utf-8"
)

documents = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
     chunk_size=250,
    chunk_overlap=50

)

chunks= text_splitter.split_documents(documents)


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="company_policies"
)
retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

history = []


PROMPT_TEMPLATE = """
You are a company policy assistant.

Answer the current question using only the provided company policy context.

Use the conversation history when needed to understand follow-up questions.

Rules:
1. Do not use outside knowledge.
2. If the answer is not in the context, say:
   "I don't know based on the company policy."
3. Keep the answer clear and concise.

Conversation History:
{history}

Context:
{context}

Question:
{question}

Answer:
"""




def format_history():
    if not history:
        return "No previous conversation."
    history_lines = []
    for item in history:

        history_lines.append(
            f"User: {item['question']}"
        )

        history_lines.append(
            f"Assistant: {item['answer']}"
        )

    
    return "\n".join(history_lines)




def ask_rag(question):
    conversation_history = format_history()
    retrieval_query = f"""
Conversation:
{conversation_history}

Current question:
{question}
"""


    relevant_chunks = retriever.invoke(retrieval_query)

    context = "\n\n".join(
        chunk.page_content
        for chunk in relevant_chunks
    )

    prompt =PROMPT_TEMPLATE.format(
        history=conversation_history,
        context=context,
        question=question
    )

    response = client.responses.create(
    model="openai/gpt-oss-120b",   # free model on Groq
    input=prompt,
)
    answer = response.output_text
    history.append(
        {
            "question": question,
            "answer": answer
        }
    )

    return answer


def main():

    print("\nCompany Knowledge RAG Assistant")
    print("Ask questions about company policies.")
    print("Type 'quit', 'exit', or 'bye' to stop.\n")

        # Keep asking questions until the user exits.
    while True:

        # Wait for user input.
        question = input("You: ")

        # Convert input to lowercase and check exit commands.
        if question.lower() in ["quit", "exit", "bye"]:
            print("Assistant: Goodbye!")
            break

        # Ignore empty questions.
        if not question.strip():
            print("Assistant: Please enter a question.")
            continue
        # Run complete RAG pipeline.
        answer = ask_rag(question)

        # Display final answer.
        print("\nAssistant:")
        print(answer)
        print()


# Run the application only when this file is executed directly.
if __name__ == "__main__":
    main()


















