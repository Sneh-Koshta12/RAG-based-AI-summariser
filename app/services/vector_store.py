import uuid
import re
from pymongo import MongoClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from app.core.config import settings

# ============================================================
# MongoDB Connection
# ============================================================
client = MongoClient(settings.MONGO_URI)
db = client[settings.MONGO_DB_NAME]
collection = db[settings.MONGO_COLLECTION_NAME]

# ============================================================
# Local Embedding Model (all-MiniLM-L6-v2 → 384 dimensions)
# ============================================================
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# ============================================================
# Vector Store Interface
# ============================================================
vector_store = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embeddings,
    index_name="vector_index"
)


# ============================================================
# SMART CHUNKING: Header-aware + Overlap + Rich Metadata
# ============================================================
def _extract_keywords(text: str, top_n: int = 15) -> list[str]:
    """
    Extracts the most frequent meaningful keywords from a chunk.
    Used for keyword-based (BM25-style) matching alongside vector search.
    """
    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'shall', 'can', 'need', 'dare', 'ought',
        'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
        'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
        'between', 'out', 'off', 'over', 'under', 'again', 'further', 'then',
        'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each',
        'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
        'just', 'because', 'but', 'and', 'or', 'if', 'while', 'that', 'this',
        'these', 'those', 'it', 'its', 'he', 'she', 'they', 'them', 'their',
        'we', 'our', 'you', 'your', 'i', 'me', 'my', 'which', 'what', 'who',
        'whom', 'also', 'about', 'up', 'any', 'page', 'per', 'etc', 'vs'
    }
    
    # Extract words (3+ chars, alphanumeric)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    words = [w for w in words if w not in stop_words]
    
    # Count frequencies
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    
    # Return top N keywords sorted by frequency
    sorted_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [kw for kw, _ in sorted_keywords[:top_n]]


def chunk_and_store_markdown(markdown_text: str, filename: str) -> dict:
    """
    SMART CHUNKING PIPELINE:
    1. Split by markdown headers (semantic boundaries)
    2. Sub-split by size with generous overlap
    3. Enrich each chunk with: doc_id, source_file, section_header, chunk_index, keywords
    4. Store embeddings + keywords in MongoDB for hybrid search
    """
    doc_id = str(uuid.uuid4())

    # --- CLEANUP: Delete previous chunks from same filename ---
    delete_result = collection.delete_many({"source_file": filename})
    if delete_result.deleted_count > 0:
        print(f"[CLEANUP] Deleted {delete_result.deleted_count} old chunks from '{filename}'")

    # ---- STEP 1: Semantic Splitting by Headers ----
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False  # Keep headers IN the chunk text for context
    )
    header_splits = markdown_splitter.split_text(markdown_text)

    # ---- STEP 2: Size Splitting with Generous Overlap ----
    # Smaller chunks (512) with big overlap (100) = more precise retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    final_chunks = text_splitter.split_documents(header_splits)

    # ---- STEP 3: Enrich Every Chunk with Metadata ----
    for idx, chunk in enumerate(final_chunks):
        # Build section path from header metadata
        section_parts = []
        for key in ["Header 1", "Header 2", "Header 3", "Header 4"]:
            if key in chunk.metadata:
                section_parts.append(chunk.metadata[key])
        
        section_header = " > ".join(section_parts) if section_parts else "General"
        
        # Extract keywords for hybrid search
        keywords = _extract_keywords(chunk.page_content)
        
        # Enrich metadata
        chunk.metadata["doc_id"] = doc_id
        chunk.metadata["source_file"] = filename
        chunk.metadata["section"] = section_header
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["keywords"] = keywords  # Stored as array for text matching

    # ---- STEP 4: Store in MongoDB via LangChain ----
    vector_store.add_documents(final_chunks)

    print(f"[INGESTION] Stored {len(final_chunks)} smart chunks for doc_id={doc_id} (file: {filename})")

    return {"doc_id": doc_id, "chunk_count": len(final_chunks)}


# ============================================================
# HYBRID SEARCH: Vector (Semantic) + Keyword (Exact Match)
# ============================================================
def hybrid_search(user_query: str, doc_id: str = None, k: int = 20) -> list[Document]:
    """
    Combines TWO search strategies to eliminate hallucination:
    
    1. VECTOR SEARCH (semantic meaning) — finds chunks with similar meaning
    2. KEYWORD SEARCH (exact match) — finds chunks with the exact words
    
    Both results are merged, deduplicated, and returned as candidates
    for the reranker to score.
    """
    results = []
    seen_texts = set()

    # ---- Strategy 1: Vector (Cosine Similarity) Search ----
    try:
        if doc_id:
            pre_filter = {"doc_id": {"$eq": doc_id}}
            vector_results = vector_store.similarity_search(
                query=user_query,
                k=k,
                pre_filter=pre_filter
            )
        else:
            vector_results = vector_store.similarity_search(query=user_query, k=k)

        for doc in vector_results:
            text_hash = hash(doc.page_content.strip())
            if text_hash not in seen_texts:
                seen_texts.add(text_hash)
                doc.metadata["search_method"] = "vector"
                results.append(doc)
    except Exception as e:
        print(f"[SEARCH] Vector search error: {e}")

    # ---- Strategy 2: Keyword (Text) Search ----
    try:
        # Extract meaningful query words for keyword matching
        query_keywords = _extract_keywords(user_query, top_n=10)
        
        if query_keywords:
            # Build MongoDB aggregation to rank chunks by how many keywords match
            match_stage = {"keywords": {"$in": query_keywords}}
            if doc_id:
                match_stage["doc_id"] = doc_id

            keyword_pipeline = [
                {"$match": match_stage},
                {"$addFields": {
                    "keyword_hits": {
                        "$size": {"$setIntersection": ["$keywords", query_keywords]}
                    }
                }},
                {"$sort": {"keyword_hits": -1}},
                {"$limit": k},
                {"$project": {
                    "text": 1, "source_file": 1, "section": 1,
                    "chunk_index": 1, "doc_id": 1, "keywords": 1, "_id": 0
                }}
            ]

            keyword_results = list(collection.aggregate(keyword_pipeline))
            
            for result in keyword_results:
                text = result.get("text", "")
                if not text:
                    continue
                text_hash = hash(text.strip())
                if text_hash not in seen_texts:
                    seen_texts.add(text_hash)
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source_file": result.get("source_file", ""),
                            "section": result.get("section", ""),
                            "chunk_index": result.get("chunk_index", 0),
                            "doc_id": result.get("doc_id", ""),
                            "search_method": "keyword"
                        }
                    )
                    results.append(doc)
    except Exception as e:
        print(f"[SEARCH] Keyword search error: {e}")

    print(f"[HYBRID SEARCH] Found {len(results)} unique chunks "
          f"(vector + keyword) for doc_id={doc_id}")
    
    return results


# ============================================================
# Document Overview / Opening Chunks (For Title, Name, Summary)
# ============================================================
def get_document_overview_chunks(doc_id: str) -> list[Document]:
    """
    Fetches opening chunks (cover page / title / early pages) and
    Abstract / Introduction / Overview section chunks for a document.
    Prevents FlashRank from dropping title/abstract chunks on broad queries
    like 'what is the project name?' or 'give me an overview'.
    """
    if not doc_id:
        return []

    projection = {
        "text": 1, "source_file": 1, "section": 1,
        "chunk_index": 1, "doc_id": 1, "_id": 0
    }
    docs = []
    seen_texts = set()

    def _add_results(cursor, method_label: str):
        for result in cursor:
            text = result.get("text", "")
            if not text:
                continue
            section = result.get("section", "")
            if "table of contents" in section.lower():
                continue
            text_hash = hash(text.strip())
            if text_hash not in seen_texts:
                seen_texts.add(text_hash)
                docs.append(Document(
                    page_content=text,
                    metadata={
                        "source_file": result.get("source_file", ""),
                        "section": section,
                        "chunk_index": result.get("chunk_index", 0),
                        "doc_id": result.get("doc_id", ""),
                        "search_method": method_label
                    }
                ))

    try:
        # 1. Opening chunks (Cover page, Title, Page 1-2)
        opening = collection.find(
            {"doc_id": doc_id, "chunk_index": {"$lte": 3}},
            projection
        ).sort("chunk_index", 1)
        _add_results(opening, "opening")

        # 2. Abstract / Overview / Summary / Introduction sections
        section_matches = collection.find(
            {
                "doc_id": doc_id,
                "section": {
                    "$regex": r"(abstract|overview|summary|introduction|objective|purpose)",
                    "$options": "i"
                }
            },
            projection
        ).sort("chunk_index", 1).limit(4)
        _add_results(section_matches, "section_match")
    except Exception as e:
        print(f"[OVERVIEW FETCH] Error: {e}")

    print(f"[OVERVIEW FETCH] Retrieved {len(docs)} opening/overview chunks for doc_id={doc_id}")
    return docs


# ============================================================
# Document Management Functions
# ============================================================
def list_documents():
    """Returns a list of all unique documents stored in the collection."""
    pipeline = [
        {"$group": {
            "_id": "$doc_id",
            "source_file": {"$first": "$source_file"},
            "chunk_count": {"$sum": 1}
        }},
        {"$sort": {"source_file": 1}}
    ]
    results = list(collection.aggregate(pipeline))
    return [
        {
            "doc_id": r["_id"],
            "filename": r.get("source_file", "unknown"),
            "chunk_count": r["chunk_count"]
        }
        for r in results if r["_id"] is not None
    ]


def delete_document(doc_id: str) -> int:
    """Deletes all chunks belonging to a specific document."""
    result = collection.delete_many({"doc_id": doc_id})
    return result.deleted_count
