from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

def generete_query_variations(query):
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

def query_rewriting(query, chat_history):
    model = ChatOpenAI(
        model='gpt-4o-mini',
        temperature=0.0
    )
    # Step 1: Make the question clear using conversation history
    if chat_history:
        messages = [
            SystemMessage(content="Given the chat history, rewrite the question to be standalone and searchable. Just return the rewritten question.")
        ] + chat_history + [
            HumanMessage(content=f"New question: {query}")
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()
    else:
        search_question = query
    return search_question