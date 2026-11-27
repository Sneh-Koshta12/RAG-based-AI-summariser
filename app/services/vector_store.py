import uuid
from pymongo import MongoClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from app.core.config import settings

# Initialize MongoDB Connection
client = MongoClient(settings.MONGO_URI)
db = client[settings.MONGO_DB_NAME]
collection = db[settings.MONGO_COLLECTION_NAME]

# Initialize Local Open-Source Embedding Model
# "all-MiniLM-L6-v2" is fast and lightweight. 
# For higher accuracy, you can change this to "BAAI/bge-small-en-v1.5"
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    # If you have an NVIDIA GPU, change "cpu" to "cuda" below
    model_kwargs={'device': 'cpu'}, 
    encode_kwargs={'normalize_embeddings': True} # Normalization improves cosine similarity search
)

# Initialize Vector Store Interface
vector_store = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embeddings,
    index_name="vector_index" 
)


def chunk_and_store_markdown(markdown_text: str, filename: str) -> dict:
    """
    Splits markdown semantically by headers, then by character limits, 
    and uploads the embedded chunks to MongoDB Atlas using local embeddings.
    
    Returns a dict with doc_id and chunk count.
    """
    # Generate a unique document ID for this upload
    doc_id = str(uuid.uuid4())
    
    # --- CLEANUP: Delete any previous chunks from this same filename ---
    # This prevents the "old document polluting new queries" problem
    delete_result = collection.delete_many({"source_file": filename})
    if delete_result.deleted_count > 0:
        print(f"[CLEANUP] Deleted {delete_result.deleted_count} old chunks from '{filename}'")

    # 1. Semantic Splitting
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    header_splits = markdown_splitter.split_text(markdown_text)

    # 2. Size Splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    final_chunks = text_splitter.split_documents(header_splits)

    # 3. Inject Metadata — both source_file AND doc_id for precise scoping
    for chunk in final_chunks:
        chunk.metadata["source_file"] = filename
        chunk.metadata["doc_id"] = doc_id

    # 4. Generate Embeddings locally and Store in MongoDB
    vector_store.add_documents(final_chunks)
    
    print(f"[INGESTION] Stored {len(final_chunks)} chunks for doc_id={doc_id} (file: {filename})")
    
    return {"doc_id": doc_id, "chunk_count": len(final_chunks)}


def search_by_document(user_query: str, doc_id: str = None, k: int = 10):
    """
    Performs vector similarity search scoped to a specific document.
    If doc_id is provided, uses a pre-filter to only search that document's chunks.
    If doc_id is None, searches all documents (legacy behavior).
    """
    if doc_id:
        # MongoDB Atlas Vector Search pre-filter: only consider chunks from this document
        pre_filter = {"doc_id": {"$eq": doc_id}}
        docs = vector_store.similarity_search(
            query=user_query, 
            k=k, 
            pre_filter=pre_filter
        )
    else:
        docs = vector_store.similarity_search(query=user_query, k=k)
    
    return docs


def list_documents():
    """
    Returns a list of all unique documents stored in the collection.
    """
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
    """
    Deletes all chunks belonging to a specific document.
    Returns the number of deleted chunks.
    """
    result = collection.delete_many({"doc_id": doc_id})
    return result.deleted_count
