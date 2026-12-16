from dotenv import load_dotenv
import os

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()


def load_documents(docs_path):
    # Load all .txt. files from the docs directory
    loader = DirectoryLoader(
        path=docs_path,
        glob='*txt',
        loader_cls=TextLoader
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f'No .txt file found in {docs_path}. Please add your documents')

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




