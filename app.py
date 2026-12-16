from dotenv import load_dotenv
import os
from pydantic import BaseModel
from typing import List
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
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
        chunk_size=100,
        chunk_overlap=0
    )

    chunks = recursive_split.split_documents(docs)
    return chunks

def vector_store(chunks, persist_dir="db/chroma_db"):
    db_path = os.path.join(persist_dir, "chroma.sqlite3")
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    collection_name = "rag_docs"

    if os.path.exists(db_path):
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
            collection_name=collection_name
        )
        vectorstore.add_documents(chunks)
    else:
        os.makedirs(persist_dir, exist_ok=True)
        vectorstore =Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
            collection_name=collection_name
        )
    print('Ingestion complete! Your documents are now ready for RAG queries')

    return vectorstore

def genereate_query_variations(query):
    # Setup
    llm = ChatOpenAI(
        model='gpt-4o-mini',
        temperature=0
    )

    #Pydantic model for structured output
    class QueryVariations(BaseModel):
        queries: List[str]

    original_query = query

    llm_with_tools = llm.with_structured_output(QueryVariations)

    prompt = f""" 
    Generate 3 different variations of this query that would help retrieve relevant documents:

    Original query: {original_query}

    Return 3 alternative queries that rephrase or approach the same question from different angles.
    """

    response = llm_with_tools.invoke(prompt)
    query_variations = response.queries

    return query_variations
