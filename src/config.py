import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama").lower()
CHROMA_COLLECTION_NAME = f"course_notes_{MODEL_PROVIDER}"
PERSIST_DIRECTORY = ROOT_DIR / f"chroma_course_notes_{MODEL_PROVIDER}"


def get_llm():
    """Return a model instance for the selected provider."""
    if MODEL_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model="llama3.1:8b", temperature=0)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def get_embeddings():
    """Return an embedding model instance for the selected provider."""
    if MODEL_PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model="nomic-embed-text")

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
