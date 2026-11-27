import requests
from flashrank import Ranker, RerankRequest
from app.core.config import settings
from app.services.vector_store import hybrid_search

# ============================================================
# FlashRank Cross-Encoder Reranker
# Fast, runs on CPU, reads question+chunk together for scoring
# ============================================================
ranker = Ranker()


# ============================================================
# QUERY REWRITING: Fix incomplete/vague user queries via LLM
# ============================================================
def rewrite_query(user_query: str) -> str:
    """
    Uses Groq LLM to rewrite incomplete or vague queries into
    clear, specific search queries. This dramatically improves
    retrieval accuracy.
    
    Example: "what about the policy?" → "What are the key details 
    and terms of the policy mentioned in the document?"
    """
    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a search query optimizer. Your ONLY job is to rewrite "
                    "the user's question into a clear, specific search query that will "
                    "find the best matching text chunks in a document database.\n\n"
                    "Rules:\n"
                    "- Output ONLY the rewritten query, nothing else\n"
                    "- Keep it concise (under 30 words)\n"
                    "- Expand abbreviations and vague references\n"
                    "- Add relevant synonyms in parentheses if helpful\n"
                    "- Do NOT add information the user didn't imply\n"
                    "- If the query is already clear and specific, return it unchanged"
                )
            },
            {"role": "user", "content": user_query}
        ],
        "temperature": 0.0,
        "max_tokens": 100
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=5
        )
        if response.status_code == 200:
            rewritten = response.json()["choices"][0]["message"]["content"].strip()
            # Sanity check: don't use rewrites that are way too long or empty
            if 5 < len(rewritten) < 200:
                print(f"[QUERY REWRITE] '{user_query}' → '{rewritten}'")
                return rewritten
    except Exception as e:
        print(f"[QUERY REWRITE] Failed (using original): {e}")

    return user_query


# ============================================================
# MAIN RAG PIPELINE: Rewrite → Hybrid Search → Rerank → Generate
# ============================================================
def query_rag_system(user_query: str, doc_id: str = None) -> dict:
    """
    Production-grade RAG pipeline:
    
    1. QUERY REWRITING   — LLM fixes vague/incomplete questions
    2. HYBRID SEARCH     — Vector (meaning) + Keyword (exact words) 
    3. RERANKING          — FlashRank cross-encoder scores question+chunk pairs
    4. STRICT GENERATION  — LLM answers ONLY from context, cites sources
    
    Returns dict with: answer, sources, rewritten_query, chunks_found, chunks_used
    """
    
    # ---- STEP 1: Query Rewriting ----
    rewritten_query = rewrite_query(user_query)

    # ---- STEP 2: Hybrid Search (Vector + Keyword) ----
    # Cast a wide net: get top 20 candidates from both search methods
    raw_docs = hybrid_search(
        user_query=rewritten_query,
        doc_id=doc_id,
        k=20
    )

    print(f"\n--- DIAGNOSTIC: HYBRID SEARCH RESULTS = {len(raw_docs)} (doc_id={doc_id}) ---")
    print(f"--- ORIGINAL QUERY: '{user_query}' ---")
    print(f"--- REWRITTEN QUERY: '{rewritten_query}' ---\n")

    if not raw_docs:
        return {
            "answer": "No relevant context found in the uploaded document. Please try rephrasing your question.",
            "sources": [],
            "rewritten_query": rewritten_query,
            "chunks_found": 0,
            "chunks_used": 0
        }

    # ---- STEP 3: Reranking with FlashRank ----
    # FlashRank is a cross-encoder: it reads (question + chunk) together
    # and assigns an accuracy score. This is MORE accurate than vector
    # similarity alone because it understands the relationship.
    passages = [
        {
            "id": idx,
            "text": doc.page_content,
            "meta": doc.metadata
        }
        for idx, doc in enumerate(raw_docs)
    ]

    rerank_request = RerankRequest(query=rewritten_query, passages=passages)
    rerank_results = ranker.rerank(rerank_request)

    # Take the TOP 5 highest-scoring chunks (up from 3 for better coverage)
    top_results = rerank_results[:5]
    
    # Build context with source citations
    context_parts = []
    sources = []
    for rank, result in enumerate(top_results, 1):
        chunk_text = result["text"]
        meta = result.get("meta", {})
        section = meta.get("section", "Unknown Section")
        source_file = meta.get("source_file", "Unknown File")
        chunk_idx = meta.get("chunk_index", "?")
        search_method = meta.get("search_method", "unknown")
        
        # Format context with source tags for the LLM
        context_parts.append(
            f"[SOURCE {rank}] (Section: {section} | File: {source_file} | Chunk #{chunk_idx})\n"
            f"{chunk_text}"
        )
        
        sources.append({
            "rank": rank,
            "section": section,
            "source_file": source_file,
            "chunk_index": chunk_idx,
            "search_method": search_method,
            "score": round(result.get("score", 0), 4),
            "preview": chunk_text[:150] + "..." if len(chunk_text) > 150 else chunk_text
        })

    context_str = "\n\n---\n\n".join(context_parts)

    print(f"[RERANKER] Selected top {len(top_results)} chunks from {len(raw_docs)} candidates")
    for s in sources:
        print(f"  Rank {s['rank']}: score={s['score']} | {s['search_method']} | {s['section']}")

    # ---- STEP 4: Strict LLM Generation with Source Citations ----
    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    system_prompt = (
        "You are a precise document analysis assistant. Follow these rules STRICTLY:\n\n"
        "RULES:\n"
        "1. Answer ONLY using the CONTEXT provided below. Do NOT use any outside knowledge.\n"
        "2. If the answer is NOT found in the context, respond EXACTLY with: "
        "'❌ This information is not found in the uploaded document.'\n"
        "3. After your answer, add a 'Sources:' section listing which [SOURCE N] you used.\n"
        "4. Be specific and quote relevant parts when possible.\n"
        "5. If the context is partially relevant, say what you found and what is missing.\n"
        "6. NEVER make up, infer, or assume information not explicitly stated in the context.\n\n"
        f"CONTEXT (from uploaded document):\n{context_str}\n\n"
        "Remember: If it's not in the context above, say so. Do not hallucinate."
    )

    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        "temperature": 0.1,  # Near-zero for maximum faithfulness
        "max_tokens": 1024
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            answer = response.json()["choices"][0]["message"]["content"]
        else:
            answer = f"LLM Generation Error (HTTP {response.status_code}): {response.text}"
    except Exception as e:
        answer = f"LLM Connection Error: {str(e)}"

    return {
        "answer": answer,
        "sources": sources,
        "rewritten_query": rewritten_query,
        "chunks_found": len(raw_docs),
        "chunks_used": len(top_results)
    }
