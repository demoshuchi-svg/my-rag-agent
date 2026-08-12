# PDF/Text RAG Chat App

A Streamlit app for uploading PDF or text files, embedding them with Google's Gemini API, storing vectors in FAISS, and asking questions in a chat-style interface.

## Requirements
- Python 3.11+ recommended
- `GOOGLE_API_KEY` environment variable set with your Gemini API key

## Setup
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root and add your API key:
   ```bash
   echo GOOGLE_API_KEY=your_api_key_here > .env
   ```
   or manually create `.env` with:
   ```text
   GOOGLE_API_KEY=your_api_key_here
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Usage
1. Open the Streamlit URL shown in the terminal.
2. Upload PDF or text files.
3. Ask questions about the uploaded content.
4. Answers include source document chunks for verification.

## Notes
- The app uses `langchain-google-genai` for both embeddings and chat.
- Source documents and chunk snippets are shown with each answer.
- Never hardcode the API key.
