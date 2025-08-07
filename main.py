import asyncio
from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import PyPDFLoader


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


class DocumentState(TypedDict):
    document_text: str
    document_summary: str


async def pdf_extraction(state: DocumentState) -> DocumentState:
    loader = PyPDFLoader("document.pdf")
    pages = []
    async for page in loader.alazy_load():
        pages.append(page.page_content)
    document_text = "\n".join(pages)
    return {"document_text": document_text}


async def pdf_summary(state: DocumentState) -> DocumentState:
    text = state["document_text"]
    prompt = f"Summarize the text in three sentences concisely. \n\n {text}"
    summary = llm.invoke(prompt)
    return {"document_summary": summary.content}


async def main():
    graph = StateGraph(state_schema=DocumentState)
    graph.add_node("extraction", pdf_extraction)
    graph.add_node("summary", pdf_summary)
    graph.add_edge(START, "extraction")
    graph.add_edge("extraction", "summary")
    graph.add_edge("summary", END)
    agent = graph.compile()
    state = {"document_text": "", "document_summary": ""}
    final_state = await agent.ainvoke(state)
    print(final_state["document_summary"])


if __name__ == "__main__":
    asyncio.run(main())
