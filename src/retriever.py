from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


def hybrid_search(chunk, vectorstore):
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={
            "k":3
        }
    )
    bm25_retriever = BM25Retriever.from_documents(chunk)
    bm25_retriever.k = 3

    # Hybrid Retriever (combination)
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3]
    )
    return hybrid_retriever

def retrieve_documents(hybrid_retriever, queries):

    all_retrieved_docs = []

    for query in queries:
        docs = hybrid_retriever.invoke(query)

        all_retrieved_docs.extend(docs)

    # Remove duplicate documents
    unique_docs = {}

    for doc in all_retrieved_docs:

        key = (
            doc.metadata.get("source"),
            doc.page_content
        )

        unique_docs[key] = doc

    retrieved_docs = list(unique_docs.values())

    return retrieved_docs