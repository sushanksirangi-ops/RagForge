# Multi-PDF Research Assistant (Console)

A simple console-based Retrieval-Augmented Generation (RAG) application.

## Features
- Interactive PDF parsing and chunking
- Google GenAI Embeddings (`models/gemini-embedding-2`)
- Local FAISS Vector Store caching
- Interactive Chat Loop with `gemini-2.5-pro`
- Inline citations to source documents

## Setup Instructions

1. **Activate Environment & Install dependencies:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

2. **Add your API Key:**
   Create a `.env` file in the root directory and add:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **Run the Application:**
   ```bash
   python main.py
   ```
