# Zadanie 3
# Utwórz agenta z dwoma narzędziami dostępnymi:
# - ładowarką pdfów
# - narzędzie do streszcznia tekstów (tu moze być inny llm, dowolnie)
# Agent dostaje pdf (przykłąd w folderze: example.pdf) i zwraca streszczoną wersję użytkownikowi


def run():
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.prompts import MessagesPlaceholder
    from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
    from langchain_core.tools import tool
    from langchain_core.output_parsers import StrOutputParser

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    @tool("pdf-loader")
    def load_pdf(file_name: str):
        """
        Loads a PDF file and returns its text content.

        :param file_name: Name of a file to load.
        :return: Text content of the PDF.
        """
        from langchain_community.document_loaders import PyPDFLoader

        file = Path(__file__).parent / file_name
        pages = PyPDFLoader(str(file)).load()

        return "\n".join(page.page_content for page in pages)

    @tool("text-summarizer")
    def summarize(text: str):
        """
        Summarizes the content of a text.

        :param text:
        :return:
        """
        summarizer = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_api_key,
            max_output_tokens=300
        )

        prompt = ChatPromptTemplate([
            ("system", "You're a bot, who summarizes texts."),
            ("user", "{text}")
        ])

        chain = prompt | summarizer | StrOutputParser()
        response = chain.invoke({"text": text})

        return response


    tools = [load_pdf, summarize]

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key
    )

    prompt = ChatPromptTemplate([
        ("system", "You're a bot, who summarizes texts using tools."),
        ("user", "{user_request}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    user_request = "Please load and summarize the PDF file: example.pdf"

    agent = create_openai_tools_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(agent=agent,
                                   tools=tools,
                                   verbose=True)

    response = agent_executor.invoke({"user_request": user_request})

    print(response)