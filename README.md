MAB — Multi-Agent-Bot RAG Streamlit app
======================================

Files in this package:
 - ingest.py         -> Standalone CLI script to ingest all files in ./docs into Chroma DB
 - app.py            -> Streamlit app with drag-and-drop upload & chat UI (uses Chroma + OpenAI)
 - requirements.txt  -> Python dependencies

How to use:
1. Create a Python virtual environment and install dependencies:
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt

2. Set your OpenAI API key in the environment or create a .env file next to the scripts:
   OPENAI_API_KEY=sk-...

3. (Optional) Put .txt/.pdf documents into ./docs and run:
   python ingest.py

4. Run the Streamlit app:
   streamlit run app.py

Notes:
 - The app persists Chroma DB data to .chromadb/ by default.
 - Chunking is simple (character-based). For production, consider token-based chunking (tiktoken) and more robust PDF extraction.
 - Using Pinecone instead of Chroma is possible — replace Chroma client code accordingly.