# KnowledgeBot - Agentic RAG Chatbot

A Streamlit-based knowledge transfer chatbot powered by **Groq + FAISS**.
Upload PDF or TXT documents, build a local vector index, and chat with your content using retrieval-augmented generation.

## Setup

### 1. Create a Groq API key

Create an API key at https://console.groq.com.

You can either paste it into the app sidebar or export it before running:

```bash
export GROQ_API_KEY="your_api_key_here"
```

### 2. Install dependencies and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Changing the model

Edit the top of `app.py`:

```python
CHAT_MODEL = "llama-3.1-8b-instant"
```
