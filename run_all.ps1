try {
    python src/build_vectorstore.py
    python src/retrievers.py
    python src/rag_answer.py
} catch {
    Write-Error "Run failed: $_"
    exit 1
}
