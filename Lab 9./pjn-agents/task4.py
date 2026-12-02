# Zadanie 1
# Uwaga: zadanie może być wykonane na przeróżne sposoby
# Stwórz Agenta AI, który zapamięta konwersacje - zarówno prompty użytkownika jak i własne odpowiedzi
# Przetestuj na podanej kowersacji


def run():
    import os
    from dotenv import load_dotenv
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI


    load_dotenv() 
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    # Test rozmowy
    messages = [
        "My name is John",
        "I live in Berlin",
        "Where do I live and what is my name?"
    ]

    prompt = ChatPromptTemplate([
        ("system", "Your name is Bob. You're a bot, who meets people and talks to them."),
        ("user", "{messages}")
    ])

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({"messages": messages})

    print(response)