from dotenv import load_dotenv
import os
from pathlib import Path
from hashlib import md5

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

def load_documents(docs_path):
    # Load all .txt. files from the docs directory
    documents = []

    for file_path in Path(docs_path).glob("*.txt"):
        content = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=content,
                metadata={"source": str(file_path)}
            )
        )
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {docs_path}")

    return documents


def chunk_documents(docs):
    # Chunk all docs using RecursiveCharacterTextSplitter
    recursive_split = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = recursive_split.split_documents(docs)
    return chunks

def vector_store(chunks, persist_dir="db/chroma_db"):
    db_path = os.path.join(persist_dir, "chroma.sqlite3")
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    collection_name = "rag_docs"

    os.makedirs(persist_dir, exist_ok=True)
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
        collection_name=collection_name

    )
    # Generate unique ID for chunks
    ids = []

    for i, chunk in enumerate(chunks):
        source = chunk.metadata["source"]
        chunk_id = md5(
            f"{source}:{i}:{chunk.page_content}".encode()
        ).hexdigest()

        ids.append(chunk_id)

    # Check existing ID
    existing_ids = set()

    for i in range(0, len(ids), 5000):
        batch_ids = ids[i:i + 5000]

        result = vectorstore.get(
            ids=batch_ids,
            include=[]
        )
        existing_ids.update(result["ids"])

    # Filter new documents
    new_chunks = []
    new_ids = []

    for chunk, chunk_id in zip(chunks, ids):
        if chunk_id not in existing_ids:
            new_chunks.append(chunk)
            new_ids.append(chunk_id)

    # Insert documents in batches
    batch_size = 5000
    for i in range(0, len(new_chunks), batch_size):
        batch_chunks = new_chunks[i:i + batch_size]
        batch_ids = new_ids[i:i + batch_size]
   
        vectorstore.add_documents(
            documents=batch_chunks,
            ids=batch_ids
        )
    
    print('Ingestion complete! Your documents are now ready for RAG queries')

    return vectorstore