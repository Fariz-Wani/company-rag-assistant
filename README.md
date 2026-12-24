# Company Policy RAG Assistant

My first Generative AI project — a conversational
Retrieval-Augmented Generation (RAG) chatbot built while
learning LangChain, vector databases, and LLM-based
applications.

The assistant answers questions about company policies
by retrieving relevant information from a local knowledge
base and generating context-based responses using Groq.

## Features

- Question answering over company policy documents
- Multi-turn conversations with in-memory chat history
- History-augmented semantic retrieval
- Local embeddings using Sentence Transformers
- Vector similarity search using Chroma
- Context-grounded answer generation
- Simple command-line interface
- No paid embedding API required

## What I Learned

- How RAG works end-to-end: document loading, chunking,
  embeddings, vector storage, retrieval, and generation
- How conversation history can improve follow-up questions
- How to connect an LLM using an OpenAI-compatible API
- How to generate embeddings locally
- How to design prompts to reduce hallucinations
- How to securely manage API keys using environment variables

## How It Works

```mermaid
flowchart TD
    subgraph Indexing["Document Indexing"]
        A[Company Policy Document] --> B[TextLoader]
        B --> C[Text Splitting]
        C --> D[HuggingFace Embeddings]
        D --> E[(Chroma Vector Store)]
    end

    subgraph RAG["Retrieval and Generation"]
        F[User Question] --> G[Retrieval Query]
        H[Conversation History] --> G
        G --> E
        E -->|Top 2 Chunks| I[Prompt Assembly]
        F --> I
        H --> I
        I --> J[Groq LLM]
        J --> K[Assistant Response]
        K -->|Update History| H
    end
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python |
| Framework | LangChain |
| Document Loader | TextLoader |
| Vector Store | Chroma |
| Embeddings | all-MiniLM-L6-v2 |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-120b |
| API Client | OpenAI Python SDK |
| Text Splitter | RecursiveCharacterTextSplitter |
| Environment Variables | python-dotenv |
| Interface | Command Line (CLI) |

## Configuration

| Parameter | Value |
|-----------|-------|
| Chunk Size | 250 characters |
| Chunk Overlap | 50 characters |
| Retrieved Chunks (k) | 2 |
| Embedding Dimensions | 384 |
| Conversation Memory | In-memory |
| Vector Storage | Non-persistent |

## Project Structure

```text
company-rag-assistant/
├── data/
│   └── companyPolicies.txt
├── .env.example
├── .gitignore
├── LICENSE
├── main.py
├── README.md
└── requirements.txt
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd company-rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Get a Groq API key from:

https://console.groq.com

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

### 5. Run the application

```bash
python main.py
```

Ask questions about company policies directly in
the terminal.

Type `quit`, `exit`, or `bye` to end the conversation.

## Limitations

- Supports only a single text document
- Uses fixed-size document chunks
- Retrieves only the top two relevant chunks
- Conversation history is lost when the application exits
- Vector embeddings are recreated at every startup
- No source citations in generated responses
- No formal retrieval or response evaluation
- No streaming responses or graphical interface

## Future Improvements

- [ ] Support PDFs and multiple documents
- [ ] Implement persistent vector storage
- [ ] Implement standalone query rewriting
- [ ] Experiment with different chunking strategies
- [ ] Add source citations
- [ ] Add conversation history limits
- [ ] Add error handling and logging
- [ ] Implement RAG evaluation metrics
- [ ] Support streaming responses
- [ ] Build a Streamlit interface

## License

See the LICENSE file for details.