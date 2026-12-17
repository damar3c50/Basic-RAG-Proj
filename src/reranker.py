from langchain_cohere import CohereRerank

def ranking_retriever(retrieved_docs, query):
    reranker = CohereRerank(
        model="rerank-english-v3.0",
        top_n=3
    )

    # Rerank retrieved documents
    reranked_docs = reranker.compress_documents(
        documents=retrieved_docs,
        query=query
    )

    return reranked_docs