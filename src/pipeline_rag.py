from src.ingestion import load_documents, chunk_documents, vector_store
from src.query_processing import query_rewriting, generete_query_variations
from src.retriever import hybrid_search, retrieve_documents
from src.reranker import ranking_retriever
from src.generation import chat_bot
from src.conversation import chat_history

documents = load_documents("/Users/admin/Desktop/AI Engineer/Basic RAG-Proj/data")
chunks = chunk_documents(documents)
vectorstore = vector_store(chunks)
hybrid_retriever = hybrid_search(chunks, vectorstore)
history = chat_history()

def rag_pipeline(query):
    search_question = query_rewriting(
        query,
        history
    )

    query_variations = generete_query_variations(
        search_question
    )

    retrieval_queries = [
        search_question
    ] + query_variations

    retrieved_docs = retrieve_documents(
        hybrid_retriever,
        retrieval_queries
    )

    reranked_docs = ranking_retriever(
        retrieved_docs,
        search_question
    )

    answer = chat_bot(
        reranked_docs,
        query,
        history
    )

    return answer
