# Company Policy RAG Assistant

My first GenAI project — a conversational RAG chatbot built while learning
LangChain and LLM-based applications.

## What I Learned

- How RAG works end-to-end: document → chunks → embeddings → vector store → retrieval → LLM
- Multi-turn conversation with history-aware retrieval
- Using free LLM APIs (Groq) to avoid costs during learning
- Local embeddings with sentence-transformers (no API needed)

## How It Works
User Question
│
▼
┌─────────────────────┐
│ Chroma (vector DB) │ ← local, top-2 retrieval
└─────────┬───────────┘
│
▼
┌─────────────────────┐
│ Prompt Assembly │ ← context + history + question
└─────────┬───────────┘
│
▼
┌─────────────────────┐
│ Groq LLM │ ← openai/gpt-oss-120b (free)
└─────────────────────┘


## Tech Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Framework | LangChain | Industry standard for LLM apps |
| Vector Store | Chroma | Local, zero-config, easy to start |
| Embeddings | `all-MiniLM-L6-v2` | Runs locally, fast, good enough for short docs |
| LLM | Groq (free tier) | No credit card, fast inference |
| Text Splitting | RecursiveCharacterTextSplitter | 250-char chunks, 50 overlap |

## Setup

```bash
git clone <your-repo-url>
cd company-rag-assistant

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

# Get a free key: https://console.groq.com
echo GROQ_API_KEY=gsk_your_key_here > .env

python main.py   

## Limitations (and what I'd improve next)

- Single `.txt` file as knowledge base → next: support PDFs, multiple files
- Fixed chunk size (250) → next: experiment with chunking strategies
- No eval → next: add a small test set to measure retrieval quality
- No streaming → next: token-by-token output for better UX   
