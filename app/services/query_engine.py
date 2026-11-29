import re
import requests
from flashrank import Ranker, RerankRequest
from app.core.config import settings
from app.services.vector_store import hybrid_search, get_document_overview_chunks

# ============================================================
# FlashRank Cross-Encoder Reranker (ms-marco-TinyBERT-L-2-v2)
# Runs on CPU, reads question+chunk together for scoring
# ============================================================
ranker = Ranker()

BROAD_QUERY_PATTERNS = [
    r"\boverview\b", r"\bsummar(y|ize|ise)\b", r"\babout\b",
    r"\bname\b", r"\btitle\b", r"\btopic\b", r"\bsubject\b",
    r"\bdescribe\b", r"\bdescription\b", r"\bbrief\b",
    r"\bintroduction\b", r"\bintro\b", r"\babstract\b",
    r"\bpurpose\b", r"\bobjective\b", r"\baim\b",
    r"\bauthor\b", r"\bmade by\b", r"\bcreated by\b",
    r"\bwhat is this (document|project|file|pdf|report)\b",
]


def _is_broad_query(query: str) -> bool:
    """Detects document-level questions (title, project name, overview, summary)."""
    q = query.lower()
    return any(re.search(pattern, q) for pattern in BROAD_QUERY_PATTERNS)


# ============================================================
# QUERY REWRITING: Fix incomplete/vague user queries via LLM
# ============================================================
def rewrite_query(user_query: str) -> str:
    """
    Uses Groq LLM to rewrite incomplete or vague queries into
    clear, specific search queries. This dramatically improves
    retrieval accuracy.
    """
    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a search query rewriter. Rewrite the user's question "
                    "to maximize retrieval from a document database.\n\n"
                    "Rules:\n"
                    "- Output ONLY the rewritten query, no explanations\n"
                    "- Always rewrite, even if the query seems clear\n"
                    "- Break compound questions into key search phrases\n"
                    "- Add likely synonyms and related terms\n"
                    "- Keep under 40 words\n\n"
                    "Examples:\n"
                    "User: 'what is this about' -> 'project overview summary introduction abstract purpose objectives scope'\n"
                    "User: 'tell me the conclusion' -> 'conclusion findings results summary key outcomes recommendations'\n"
                    "User: 'what tools were used' -> 'tools technologies frameworks libraries software stack methodology implementation'"
                )
            },
            {"role": "user", "content": user_query}
        ],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 300
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10
        )
        if response.status_code == 200:
            msg = response.json()["choices"][0]["message"]
            rewritten = (msg.get("content") or "").strip()
            rewritten = rewritten.strip('"').strip("'")  # Remove quotes if LLM wraps it
            if 3 < len(rewritten) < 300:
                print(f"[QUERY REWRITE] '{user_query}' -> '{rewritten}'")
                return rewritten
            else:
                print(f"[QUERY REWRITE] Bad length ({len(rewritten)}), using original")
        else:
            print(f"[QUERY REWRITE] HTTP {response.status_code}: {response.text[:200]}")
    except Exception as e:
        print(f"[QUERY REWRITE] Failed (using original): {e}")

    return user_query


# ============================================================
# MAIN RAG PIPELINE: Rewrite -> Hybrid Search -> Rerank -> Generate
# ============================================================
def query_rag_system(user_query: str, doc_id: str = None) -> dict:
    """
    Production-grade RAG pipeline:
    
    1. QUERY REWRITING   - LLM expands vague questions into search terms
    2. HYBRID SEARCH     - Vector (meaning) + Keyword (exact words) 
    3. RERANKING         - FlashRank cross-encoder scores question+chunk pairs
    4. STRICT GENERATION - LLM answers ONLY from context, cites sources
    """
    
    # ---- STEP 1: Query Rewriting ----
    rewritten_query = rewrite_query(user_query)

    # ---- STEP 2: Hybrid Search (Vector + Keyword) ----
    # Use BOTH original AND rewritten query for maximum recall
    raw_docs = hybrid_search(
        user_query=rewritten_query,
        doc_id=doc_id,
        k=20
    )

    # Also search with original query to catch exact matches the rewrite might miss
    if rewritten_query != user_query:
        original_docs = hybrid_search(
            user_query=user_query,
            doc_id=doc_id,
            k=10
        )
        # Merge, dedup by content hash
        seen = {hash(d.page_content.strip()) for d in raw_docs}
        for doc in original_docs:
            h = hash(doc.page_content.strip())
            if h not in seen:
                seen.add(h)
                raw_docs.append(doc)

    print(f"\n--- DIAGNOSTIC: TOTAL CANDIDATES = {len(raw_docs)} (doc_id={doc_id}) ---")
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
    # Uses the ORIGINAL user query for reranking (not rewritten)
    # because the reranker needs to understand the actual user intent
    passages = [
        {
            "id": idx,
            "text": doc.page_content,
            "meta": doc.metadata
        }
        for idx, doc in enumerate(raw_docs)
    ]

    rerank_request = RerankRequest(query=user_query, passages=passages)
    rerank_results = ranker.rerank(rerank_request)

    # For broad/identity queries (project name, overview, abstract, intro),
    # force-include opening/abstract chunks so FlashRank doesn't drop the title page
    if doc_id and _is_broad_query(user_query):
        overview_docs = get_document_overview_chunks(doc_id)
        top_results = []
        seen_texts = set()

        for doc in overview_docs[:5]:
            t_hash = hash(doc.page_content.strip())
            if t_hash not in seen_texts:
                seen_texts.add(t_hash)
                top_results.append({
                    "text": doc.page_content,
                    "meta": doc.metadata,
                    "score": 1.0
                })

        for res in rerank_results:
            if len(top_results) >= 8:
                break
            t_hash = hash(res["text"].strip())
            if t_hash not in seen_texts:
                seen_texts.add(t_hash)
                top_results.append(res)
    else:
        # Take the TOP 5 highest-scoring chunks for specific queries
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
        
        # Get raw score - use scientific notation for very small scores
        raw_score = result.get("score", 0)
        score_val = float(raw_score)
        
        # Format context with source tags for the LLM
        context_parts.append(
            f"[SOURCE {rank}] (Section: {section} | File: {source_file} | Chunk #{chunk_idx})\n"
            f"{chunk_text}"
        )
        
        sources.append({
            "rank": rank,
            "section": section,
            "source_file": source_file,
            "chunk_index": int(chunk_idx) if str(chunk_idx).isdigit() else 0,
            "search_method": search_method,
            "score": score_val,
            "preview": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
        })

    context_str = "\n\n---\n\n".join(context_parts)

    print(f"[RERANKER] Selected top {len(top_results)} chunks from {len(raw_docs)} candidates")
    for s in sources:
        print(f"  Rank {s['rank']}: score={s['score']:.6f} | {s['search_method']} | {s['section']}")

    # ---- STEP 4: Strict LLM Generation with Source Citations ----
    api_headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    system_prompt = (
        "You are a precise document analysis assistant. Follow these rules STRICTLY:\n\n"
        "RULES:\n"
        "1. Answer ONLY using the CONTEXT provided below (including document titles, headings, and section labels). Do NOT use any outside knowledge.\n"
        "2. If the answer is NOT found anywhere in the context, respond EXACTLY with: "
        "'This information is not found in the uploaded document.'\n"
        "3. After your answer, add a 'Sources:' section listing which [SOURCE N] you used.\n"
        "4. Be specific and quote relevant parts when possible. If a title or heading states the project/document name, state it clearly.\n"
        "5. If the context is partially relevant, say what you found and what is missing.\n"
        "6. NEVER make up, infer, or assume information not stated in the context.\n\n"
        f"CONTEXT (from uploaded document):\n{context_str}\n\n"
        "Remember: If it's not in the context above, say so. Do not hallucinate."
    )

    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        "temperature": 0.1,
        "reasoning_effort": "low",
        "max_tokens": 2048
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=api_headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            msg = response.json()["choices"][0]["message"]
            answer = (msg.get("content") or "").strip()
            if not answer:
                answer = "LLM returned an empty response. Please try rephrasing your question."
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
