from pathlib import Path
from app.core.config import settings

# --- Primary Parser: LlamaParse (Cloud, High-Fidelity) ---
try:
    from llama_parse import LlamaParse
    parser = LlamaParse(
        api_key=settings.LLAMA_CLOUD_API_KEY,
        result_type="markdown",
        verbose=True
    )
    LLAMAPARSE_AVAILABLE = True
except Exception:
    LLAMAPARSE_AVAILABLE = False
    parser = None


def _parse_with_llamaparse(file_path: str) -> str:
    """
    Uploads a PDF to LlamaCloud to extract text while 
    preserving complex structures like tables in Markdown.
    """
    documents = parser.load_data(file_path)
    markdown_content = [doc.text for doc in documents]
    return "\n\n".join(markdown_content)


def _parse_with_pymupdf(file_path: str) -> str:
    """
    Fallback: Extracts text locally using PyMuPDF (fitz).
    No network needed. Handles basic text well but won't preserve
    table structures as Markdown. Fast and reliable for demos.
    """
    import fitz  # PyMuPDF
    
    doc = fitz.open(file_path)
    pages = []
    
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")  # Plain text extraction
        if text.strip():
            # Add a markdown header per page for downstream chunking
            pages.append(f"## Page {page_num}\n\n{text.strip()}")
    
    doc.close()
    return "\n\n".join(pages)


def parse_pdf_document(file_path: str) -> str:
    """
    Parses a PDF using LlamaParse (primary, cloud-based) with
    automatic fallback to PyMuPDF (local) if the network is down.
    """
    # Try LlamaParse first (better quality, needs network)
    if LLAMAPARSE_AVAILABLE:
        try:
            print("[INGESTION] Attempting LlamaParse (cloud)...")
            result = _parse_with_llamaparse(file_path)
            print("[INGESTION] LlamaParse succeeded.")
            return result
        except Exception as e:
            print(f"[INGESTION] LlamaParse failed: {e}")
            print("[INGESTION] Falling back to PyMuPDF (local)...")
    
    # Fallback to PyMuPDF (local, no network needed)
    try:
        result = _parse_with_pymupdf(file_path)
        print("[INGESTION] PyMuPDF fallback succeeded.")
        return result
    except ImportError:
        raise RuntimeError(
            "Both LlamaParse and PyMuPDF failed. "
            "Install PyMuPDF with: pip install PyMuPDF"
        )
