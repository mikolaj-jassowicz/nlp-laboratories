# Zadanie 2
# 1) Załaduj klucz Gemini API key
# 2) Stwórz funkcję wiki-search, która przyjmuje temat zapytania i zwraca krótki opis z wikipedii
# 3) Tworzymy Agenta LangChain sugerowany model="gemini-2.5-flash"
# 4) Agent korzysta z narzędzia jeśli nie zna odpowiedzi
# 5) Agent zwraca odpwiedź


def run():
    import os
    import wikipedia  
    from dotenv import load_dotenv
    from langchain.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
    from langchain_core.prompts import MessagesPlaceholder

    # The library's default User-Agent is shared by many users and gets rate-limited (HTTP 429).
    wikipedia.set_user_agent("pjn-lab-agent/1.0 (student project)")

    @tool("search")
    def wiki_search(topic: str):
        """
        Search Wikipedia for the answer to given topic.

        Args:
            topic: The topic to search for.
        """

        try:
            return wikipedia.summary(topic, sentences=3, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            return wikipedia.summary(e.options[0], sentences=3, auto_suggest=False)
        except wikipedia.exceptions.PageError:
            return f"No Wikipedia page found for '{topic}'."
        except Exception as e:
            return f"Wikipedia search failed: {e}"

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    tools = [wiki_search]

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key,
        max_output_tokens=300
    )

    user_inputs = [
        "Remind me to buy milk",
        "Tell me about Python programming",
        "Tell me about the Eiffel Tower"
    ]

    prompt = ChatPromptTemplate([
        ("system", "Your name is Bob. You're a bot, that gives answers on various topics. If you don't know the correct answer, then you use search tool to find the answer using Wikipedia. Answer briefly (2-3 sentences)."),
        ("user", "{user_inputs}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(agent=agent,
                                   tools=tools,
                                   verbose=True)

    response = agent_executor.invoke({"user_inputs": user_inputs})

    print(response)