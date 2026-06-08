from pathlib import Path

from langchain_core.documents import Document


def load_documents(path: Path):
    """Load sample documents from a simple metadata text file."""
    if not path.exists():
        raise FileNotFoundError(f"Sample notes file not found: {path}")

    documents = []
    metadata = {}

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("# source:"):
            metadata = {}
            parts = [part.strip() for part in line[1:].split("|")]
            for part in parts:
                key, value = [value.strip() for value in part.split(":", 1)]
                if key in {"lecture", "page"}:
                    metadata[key] = int(value)
                else:
                    metadata[key] = value
        else:
            if not metadata:
                continue
            documents.append(Document(page_content=line, metadata=metadata.copy()))

    return documents
