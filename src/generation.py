from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from src.conversation import chat_history

def chat_bot(ranking_retrieve, query, history):
    history = chat_history()
    model = ChatOpenAI(
        model='gpt-4o-mini',
        temperature=0.0
    )
    # Step 2: Crate Final Prompt
    input_prompt = f""" 
    Based on the following documents, please answer this question: {query}

    Documents: {chr(10).join([f" - {doc.page_content}" for doc in ranking_retrieve])}

    Instructions:
    - Use only the information provided in the documents.
    - Do not make up information.
    - If the documents don't contain the answer, clearly state that the information is unavailable.
    - Provide a clear and concise answer.
    - If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents.
    """

    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history.")
    ] + history + [
        HumanMessage(content=input_prompt)
    ]

    result = model.invoke(messages)
    answer = result.content

    # Step 3: History of conversation
    history.append(HumanMessage(content=query))
    history.append(AIMessage(content=answer))

    return answer