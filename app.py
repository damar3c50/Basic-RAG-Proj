from src.pipeline_rag import rag_pipeline


while True:
    query = input("\nYou: ")

    if query.lower() in ["exit", "quit", "keluar", "stop"]:
        break

    answer = rag_pipeline(query)

    print("\nAssistant:", answer)
