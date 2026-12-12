# Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) system that answers questions from a set of documents, using only free and open-source tools that run locally. No paid APIs are needed.

A user asks a question in a chat interface. The system retrieves the most relevant chunks of the documents and a local language model writes an answer grounded in them. Each answer shows its source file and page.

## How It Works

```
data/ (PDF, TXT, MD)
   |
   v
loader.py   -> reads files page by page
   |
   v
ingest.py   -> splits text into chunks -> creates embeddings -> stores in ChromaDB
   |
   v
chroma_db/  (persistent vector store)
   |
   v
rag.py      -> embeds the question -> retrieves top-k chunks -> builds prompt
   |
   v
Ollama (Llama 3.2 3B) -> generates an answer using only the retrieved context
   |
   v
app.py      -> Streamlit chat UI showing the answer and its sources
```

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 |
| Document loading | pypdf |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (local, cosine similarity) |
| LLM | Ollama running Llama 3.2 (3B) |
| Demo app | Streamlit |
| Evaluation | pandas |

## Project Structure

```
RAG/
├── data/                  # your documents (PDF, TXT, MD)
├── chroma_db/             # vector store (created by ingest.py)
├── config.py              # chunk size, model names, top-k
├── loader.py              # document loading
├── ingest.py              # chunking, embedding, indexing
├── rag.py                 # retrieval and generation
├── app.py                 # Streamlit chat app
├── evaluate.py            # evaluation script
├── test_questions.json    # test set with expected answers
├── requirements.txt
└── README.md
```

## Setup

### 1. Install Ollama and the model

Download and install Ollama from https://ollama.com/download, then pull the model:

```
ollama pull llama3.2:3b
```

If `ollama` is not recognized on Windows, use the full path instead:

```
%LOCALAPPDATA%\Programs\Ollama\ollama.exe pull llama3.2:3b
```

Keep the Ollama app running in the background while using the project.

### 2. Install Python dependencies

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Mac/Linux, activate with `source venv/bin/activate`.

### 3. Add your documents

Place 5-10 PDF, TXT or MD files in the `data/` folder, for example NCERT chapters, public FAQ pages or Wikipedia articles on one topic.

## Usage

Build the vector index (re-run whenever documents or chunk settings change):

```
python ingest.py
```

Start the chat app:

```
python -m streamlit run app.py
```

Open http://localhost:8501 and ask questions. Expand **Sources** under an answer to see the file, page and similarity score of each retrieved chunk.

## Configuration

All settings are in `config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` | 800 | Characters per chunk |
| `CHUNK_OVERLAP` | 150 | Characters shared between neighbouring chunks |
| `EMBED_MODEL` | all-MiniLM-L6-v2 | Embedding model |
| `TOP_K` | 4 | Chunks retrieved per question |
| `LLM_MODEL` | llama3.2:3b | Ollama model name |
| `TEMPERATURE` | 0.1 | Lower values give more factual answers |

After changing `CHUNK_SIZE`, `CHUNK_OVERLAP` or `EMBED_MODEL`, run `python ingest.py` again.

## Evaluation

Add 10-15 questions to `test_questions.json`:

```json
{
  "question": "What is photosynthesis?",
  "expected_answer": "The process by which plants make food using sunlight.",
  "expected_source": "biology_chapter.pdf",
  "keywords": ["plants", "sunlight", "food"]
}
```

Run the evaluation:

```
python evaluate.py --judge
```

It reports:

- **Retrieval hit@k**: whether the expected source file was among the retrieved chunks.
- **Keyword score**: the fraction of expected keywords found in the answer.
- **Judge score**: a 1-5 rating from the local LLM comparing the answer to the expected answer (only with `--judge`).

Per-question details are saved to `eval_results.csv`.

## Experiments

Change one setting at a time, re-run `python ingest.py` and `python evaluate.py`, and record the scores:

| Experiment | Values to compare |
|---|---|
| Chunk size | 400 / 800 / 1200 |
| Chunk overlap | 0 / 150 / 300 |
| Top-k | 2 / 4 / 6 |
| LLM | llama3.2:3b vs mistral:7b |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No documents found` | Add files to the `data/` folder |
| `Index not found` in the app | Run `python ingest.py` first |
| `model not found` | Run `ollama list` and make sure `LLM_MODEL` in `config.py` matches |
| Connection refused / Ollama error | Start the Ollama app |
| `pip.exe` blocked on Windows | Use `python -m pip install ...` |
| Ollama download keeps failing | Re-run the pull command (it resumes), or try another network |

## Limitations

- Answers are only as good as the retrieved chunks. If the right chunk is not retrieved, the answer will be incomplete or "not found".
- Scanned PDFs without a text layer are not supported (no OCR).
- A 3B model can miss details or misread complex questions. A larger model such as Mistral 7B improves quality but runs slower.

## Author

Namita P
