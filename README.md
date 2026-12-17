# Basic RAG Project

A simple Retrieval-Augmented Generation (RAG) project built as a practical implementation of the concepts learned from [RAG Learning Repository](https://github.com/damar3c50/RAG).

## About The Project

This project is a simple implementation of a Retrieval-Augmented Generation (RAG) system using Python, LangChain, ChromaDB, OpenAI, and Cohere.

The main purpose of this project is to implement and experiment with the RAG concepts learned from the learning materials, then combine them into a single modular RAG pipeline.

Besides implementing the fundamental RAG workflow, this project also introduces several additional improvements, including:

- **Batch Vector Insertion:** Inserting documents into ChromaDB in batches to avoid exceeding database batch-size limitations.
- **Unique Chunk IDs:** Generating deterministic IDs using MD5 hashing based on document source, chunk index, and content to prevent duplicate document insertion.
- **Duplicate Document Removal:** Removing duplicate documents retrieved from multiple queries before sending them to the reranker.
- **Query Rewriting:** Rewriting follow-up questions based on conversation history to make them standalone and easier to retrieve.
- **Query Variations:** Generating alternative search queries to improve retrieval coverage.
- **Conversation History:** Maintaining conversation context across multiple user interactions.

This is an educational project intended to explore how different RAG components work together in a practical application.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG workflow orchestration |
| OpenAI GPT-4o-mini | Query processing and answer generation |
| OpenAI Embeddings | Document embedding |
| ChromaDB | Vector database |
| BM25 | Keyword-based retrieval |
| EnsembleRetriever | Hybrid search using weighted Reciprocal Rank Fusion |
| Cohere Rerank | Document reranking |

## Project Structure

```text
Basic RAG-Proj/
│
├── data/
│   ├── SpaceX.txt
│   ├── Nvidia.txt
│   └── Microsoft.txt
│
├── db/
│   └── chroma_db/
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── query_processing.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── generation.py
│   ├── conversation.py
│   └── pipeline_rag.py
│
├── app.py
├── .env
├── .gitignore
└── requirements.txt
```

## RAG Workflow

The project consists of two main processes: Document Ingestion and Query Processing.

### 1. Document Ingestion

The ingestion process prepares documents before they can be used for retrieval.

**Step 1 — Document Loading**

Load all `.txt` documents from the `data/` directory using a custom document loader.

**Step 2 — Document Chunking**

Split documents into smaller chunks using `RecursiveCharacterTextSplitter`.

Current configuration:

- Chunk size: 1000
- Chunk overlap: 200

**Step 3 — Generate Embeddings**

Convert document chunks into vector representations using OpenAI Embeddings (`text-embedding-3-small`).

**Step 4 — Store in ChromaDB**

Store document chunks and their embeddings in ChromaDB using cosine similarity.

Additional improvements:

- Generate unique IDs for every chunk using MD5 hashing.
- Check existing IDs before inserting new documents.
- Insert documents in batches of 5000 to avoid exceeding ChromaDB batch-size limitations.

### 2. Query Processing and Retrieval

When a user submits a question, the RAG pipeline processes it through the following steps.

**Step 1 — Query Rewriting**

Rewrite the user's question based on previous conversation history.

This helps transform follow-up questions into standalone queries.

Example:

```text
Previous question:
What projects has SpaceX completed?

Follow-up question:
What about Falcon 9?

Rewritten question:
What are the major achievements and milestones
of SpaceX's Falcon 9 rocket?
```

**Step 2 — Query Variations**

Generate three alternative search queries using GPT-4o-mini.

The purpose is to explore different ways of expressing the same information need and improve retrieval coverage.

**Step 3 — Hybrid Search**

Perform hybrid retrieval using two retrieval methods:

- **Vector Search:** Retrieves semantically similar documents using embeddings and ChromaDB.
- **BM25:** Retrieves documents based on keyword relevance.

The results are combined using `EnsembleRetriever` with weighted Reciprocal Rank Fusion (RRF).

Current weights:

- Vector Search: 0.7
- BM25: 0.3

The main rewritten query and its three variations are used for retrieval.

**Step 4 — Document Deduplication**

Combine the retrieved documents from all queries and remove duplicate chunks based on their source and content.

This prevents the same document from being processed repeatedly during reranking.

**Step 5 — Document Reranking**

Use Cohere Rerank (`rerank-english-v3.0`) to evaluate the relevance of retrieved documents against the rewritten search query.

The system keeps the top 3 most relevant documents.

**Step 6 — Answer Generation**

Pass the following information to GPT-4o-mini:

- Original user question.
- Retrieved documents after reranking.
- Previous conversation history.

The LLM generates an answer based only on the provided documents and is instructed not to make up information.

**Step 7 — Conversation History**

Store the original user question and generated answer in conversation history.

This allows the system to understand follow-up questions in subsequent interactions.

## Overall Architecture

```text
                 USER QUESTION
                       |
                       v
                QUERY REWRITING
                       |
                       v
              QUERY VARIATIONS
                (3 variations)
                       |
                       v
                 HYBRID SEARCH
                 /           \
          VECTOR SEARCH     BM25
                 \           /
                       |
                       v
               DOCUMENT MERGING
                       |
                       v
                 DEDUPLICATION
                       |
                       v
                COHERE RERANKER
                  (Top 3 Docs)
                       |
                       v
               ANSWER GENERATION
                       |
                       v
                UPDATE HISTORY
                       |
                       v
                  FINAL ANSWER
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/damar3c50/RAG.git
cd RAG
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys

Create a `.env` file in the project root directory.

```env
OPENAI_API_KEY=your_openai_api_key
COHERE_API_KEY=your_cohere_api_key
```

### 4. Add Documents

Place your `.txt` documents inside the `data/` directory.

### 5. Run the Application

```bash
python app.py
```

## Learning Objectives

Through this project, I aim to understand and implement:

- Document ingestion and chunking strategies.
- Vector embeddings and vector databases.
- Semantic search and keyword-based retrieval.
- Hybrid search and Reciprocal Rank Fusion.
- Multi-query retrieval.
- Query rewriting and history-aware retrieval.
- Document reranking.
- Context-based answer generation.
- Conversation history management.

## Disclaimer

This project is built for learning and experimentation purposes. It is a simple implementation of RAG concepts and is not intended to be a production-ready system.

The implementation may evolve as I continue learning and experimenting with different RAG techniques.

---

**Learning Reference:** [RAG Learning Repository](https://github.com/damar3c50/RAG)