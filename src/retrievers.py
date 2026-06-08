import sys
from typing import Optional
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from src.config import CHROMA_COLLECTION_NAME, PERSIST_DIRECTORY, get_embeddings, get_llm


class SearchPlan(BaseModel):
    query: str = Field(description="Short semantic search query")
    lecture: Optional[int] = Field(default=None, description="Lecture number if mentioned")
    source: Optional[str] = Field(default=None, description="Exact source file if mentioned")
    page: Optional[int] = Field(default=None, description="Page number if mentioned")


def load_vectorstore():
    return Chroma(
        persist_directory=str(PERSIST_DIRECTORY),
        embedding_function=get_embeddings(),
        collection_name=CHROMA_COLLECTION_NAME,
    )


def clean_content(text: str) -> str:
    """Remove wrapper markers and repeated duplicate text from compressed content."""
    if ">>>" in text and "<<<" in text:
        start = text.index(">>>") + 3
        end = text.index("<<<", start)
        inner = text[start:end].strip()
        if inner and inner in text[end:]:
            return inner
        return inner
    return text.strip()


def show_docs(docs, title="Documents"):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for i, d in enumerate(docs, start=1):
        print(f"\nDocument {i}")
        print("- content:", clean_content(d.page_content))
        print("- metadata:", d.metadata)


def make_filter(plan: SearchPlan):
    filter_dict = {}
    if plan.lecture is not None and plan.lecture > 0:
        filter_dict["lecture"] = plan.lecture
    if plan.source is not None and plan.source != "":
        filter_dict["source"] = plan.source
    if plan.page is not None and plan.page > 0:
        filter_dict["page"] = plan.page
    return filter_dict or None


SELF_QUERY_PROMPT = (
    "Convert this user question into a search plan. "
    "Available lectures are 1, 2, and 3. "
    "If the question says first lecture, use lecture=1. "
    "If it says second lecture, use lecture=2. "
    "If it says third lecture, use lecture=3. "
    "Question: {question}"
)


def similarity_search(vectordb, query, k=3, filter=None):
    return vectordb.similarity_search(query, k=k, filter=filter)


def mmr_search(vectordb, query, k=3, fetch_k=8):
    return vectordb.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)


def self_query_search(vectordb, question, k=3):
    llm = get_llm()
    structured_llm = llm.with_structured_output(SearchPlan)
    plan = structured_llm.invoke(SELF_QUERY_PROMPT.format(question=question))
    print("LLM search plan:", plan)
    filter_dict = make_filter(plan)
    print("Filter:", filter_dict)
    return vectordb.similarity_search(plan.query, k=k, filter=filter_dict)


def get_compression_retriever(vectordb, llm, k=4):
    try:
        from langchain.retrievers import ContextualCompressionRetriever
        from langchain.retrievers.document_compressors import LLMChainExtractor
    except Exception:
        from langchain_classic.retrievers import ContextualCompressionRetriever
        from langchain_classic.retrievers.document_compressors import LLMChainExtractor

    compressor = LLMChainExtractor.from_llm(llm)
    base_retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": k})
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )


def retrieve(retriever, query):
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    return retriever.get_relevant_documents(query)


def get_rag_prompt():
    return ChatPromptTemplate.from_template(
        """
You are a helpful study assistant.
Answer the question using only the context below.
If the answer is not in the context, say you do not know from the given notes.

Question:
{question}

Context:
{context}

Answer:
"""
    )


def format_docs(docs):
    return "\n\n".join(
        f"Source: {d.metadata}\nContent: {d.page_content}"
        for d in docs
    )


if __name__ == "__main__":
    vectordb = load_vectorstore()
    question = "what did the lecturer say about MATLAB?"

    show_docs(similarity_search(vectordb, question, k=3), "Similarity Search Results")
    show_docs(mmr_search(vectordb, question, k=3, fetch_k=8), "MMR Search Results")
    show_docs(self_query_search(vectordb, question, k=3), "Self-query Style Results")
    llm = get_llm()
    compression_retriever = get_compression_retriever(vectordb, llm, k=4)
    compressed_docs = retrieve(compression_retriever, question)
    show_docs(compressed_docs, "Compressed Results")
