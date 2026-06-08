import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from langchain_chroma import Chroma

from src.config import CHROMA_COLLECTION_NAME, PERSIST_DIRECTORY, get_embeddings
from src.dataset import load_documents


def build_vectorstore(documents, embeddings):
    if PERSIST_DIRECTORY.exists():
        try:
            shutil.rmtree(PERSIST_DIRECTORY)
        except PermissionError as exc:
            print("Could not remove existing Chroma directory because it is in use:", exc)
            print("Close any running notebook or process using the database, then rerun this script.")
            raise

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIRECTORY),
        collection_name=CHROMA_COLLECTION_NAME,
    )
    return vectordb


if __name__ == "__main__":
    sample_path = ROOT_DIR / "data" / "sample_notes.txt"
    documents = load_documents(sample_path)
    embeddings = get_embeddings()

    vectordb = build_vectorstore(documents, embeddings)
    print("Saved vector database to:", PERSIST_DIRECTORY)
    print("Number of stored chunks:", vectordb._collection.count())
