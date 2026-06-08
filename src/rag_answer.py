import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import get_llm
from src.retrievers import format_docs, get_rag_prompt, load_vectorstore, mmr_search


def answer_question(question, k=3, fetch_k=8):
    llm = get_llm()
    vectordb = load_vectorstore()
    retrieved_docs = mmr_search(vectordb, question, k=k, fetch_k=fetch_k)

    rag_chain = get_rag_prompt() | llm
    context = format_docs(retrieved_docs)

    return rag_chain.invoke({
        "question": question,
        "context": context,
    })


if __name__ == "__main__":
    final_question = "What did the lecturer say about MATLAB and Octave?"
    answer = answer_question(final_question, k=3, fetch_k=8)
    print(answer)
