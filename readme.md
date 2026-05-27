# RAG Q&A Chatbot using GROQ LLM

This project is a simple Retrieval-Augmented Generation (RAG) chatbot built using LangChain, GROQ LLM, ChromaDB, and Streamlit.
Users can upload PDF documents and ask questions based on the uploaded content.

---

## Features

- Upload PDF files
- Ask questions from uploaded documents
- Context-aware chat history
- Fast responses using GROQ LLM
- Vector database using ChromaDB
- Streamlit user interface

---

## Technologies Used

- Python
- Streamlit
- LangChain
- GROQ API
- ChromaDB
- HuggingFace Embeddings
- PyPDFLoader

---

## Project Structure

```bash
.
├── app.py
├── chroma/
├── temp.pdf
├── .env
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot
```

---

### Create Virtual Environment

```bash
python -m venv .venv
```

Activate virtual environment:

#### Windows

```bash
.venv\Scripts\activate
```

#### Linux / Mac

```bash
source .venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file and add your GROQ API key.

```env
GROQ_API_KEY=your_api_key_here
```

---

## Run the Application

```bash
streamlit run app.py
```

---

## How It Works

1. User uploads a PDF file.
2. PDF text is extracted using PyPDFLoader.
3. Text is divided into chunks using RecursiveCharacterTextSplitter.
4. Chunks are converted into embeddings using HuggingFace embeddings.
5. Embeddings are stored in ChromaDB.
6. User asks questions about the uploaded PDF.
7. Retriever finds relevant context.
8. GROQ LLM generates answers based on retrieved content.

---

## Example Use Cases

- Research paper assistant
- PDF question answering system
- Study notes assistant
- AI document chatbot

---

## Future Improvements

- Multiple PDF support
- Better UI design
- Voice input support
- Chat export feature
- Cloud deployment

---

## Author

Vansh Chauhan

AI Engineer and Machine Learning Enthusiast

GitHub: Add Your GitHub Link
LinkedIn: Add Your LinkedIn Link

---

## License

This project is open-source and available under the MIT License.

