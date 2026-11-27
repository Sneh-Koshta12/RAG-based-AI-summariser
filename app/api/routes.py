import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from app.services.ingestion import parse_pdf_document
from app.services.vector_store import chunk_and_store_markdown, list_documents, delete_document
from app.services.query_engine import query_rag_system

router = APIRouter()

@router.post("/ingest/")
def ingest_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.file.read())
            tmp_path = tmp_file.name
            
        # 1. Phase 1: Extract structured Markdown
        parsed_markdown = parse_pdf_document(tmp_path)
        
        # 2. Phase 2: Chunk, Embed, and Store in Database (now returns doc_id)
        result = chunk_and_store_markdown(parsed_markdown, file.filename)
        
        return {
            "filename": file.filename,
            "doc_id": result["doc_id"],
            "status": "success",
            "message": f"Document processed and split into {result['chunk_count']} vectorized chunks.",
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
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    try:
        answer = query_rag_system(question, doc_id=doc_id)
        return {
            "question": question, 
            "doc_id": doc_id,
            "answer": answer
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
