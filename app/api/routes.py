import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from app.services.ingestion import parse_pdf_document
from app.services.vector_store import chunk_and_store_markdown, list_documents, delete_document
from app.services.query_engine import query_rag_system

router = APIRouter()


@router.post("/ingest/")
def ingest_document(file: UploadFile = File(...)):
    """
    Ingests a PDF document:
    1. Parse PDF → Markdown (LlamaParse or PyMuPDF fallback)
    2. Smart chunk by headers + size with overlap
    3. Extract keywords per chunk for hybrid search
    4. Generate embeddings and store in MongoDB Atlas
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.file.read())
            tmp_path = tmp_file.name

        # Phase 1: Extract structured Markdown
        parsed_markdown = parse_pdf_document(tmp_path)

        # Phase 2: Smart Chunk, Embed, and Store
        result = chunk_and_store_markdown(parsed_markdown, file.filename)

        return {
            "filename": file.filename,
            "doc_id": result["doc_id"],
            "status": "success",
            "message": f"Document processed into {result['chunk_count']} smart chunks with keyword indexing.",
            "extracted_preview": parsed_markdown[:500] + "..."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.get("/query/")
def query_document(
    question: str,
    doc_id: str = Query(default=None, description="Document ID to scope the search to")
):
    """
    Full RAG pipeline:
    1. Query Rewriting (LLM fixes vague questions)
    2. Hybrid Search (Vector + Keyword)
    3. Cross-Encoder Reranking (FlashRank)
    4. Strict LLM Generation with source citations
    """
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = query_rag_system(question, doc_id=doc_id)
        return {
            "question": question,
            "doc_id": doc_id,
            "rewritten_query": result["rewritten_query"],
            "answer": result["answer"],
            "sources": result["sources"],
            "chunks_found": result["chunks_found"],
            "chunks_used": result["chunks_used"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/")
def get_documents():
    """Lists all documents currently stored in the vector database."""
    try:
        docs = list_documents()
        return {"documents": docs, "total": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    """Deletes all chunks belonging to a specific document."""
    try:
        deleted_count = delete_document(doc_id)
        if deleted_count == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {
            "doc_id": doc_id,
            "status": "deleted",
            "chunks_removed": deleted_count
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
