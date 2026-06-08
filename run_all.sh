#!/usr/bin/env bash
set -euo pipefail
python src/build_vectorstore.py
python src/retrievers.py
python src/rag_answer.py
