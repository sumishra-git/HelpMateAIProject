"""
Mr.HelpMate AI - RAG app 
"""

from functions import get_collection, build_vector_db, embed, SQLiteCache, client, CHAT_MODEL, Reranker
from helper import DEFAULT_QUERIES, BASE_PROMPT, FEW_SHOT

PDF_PATH = "data/Principal-Sample-Life-Insurance-Policy.pdf"
TOP_K, FINAL_K = 8, 3

# ---------------- SEARCH ----------------
def search(query, cache):
    # Search in Cache first
    cached = cache.get(query)
    if cached: 
        return cached["docs"]

    # If not cached, Search in chromaDB
    q_vec = embed(query)
    col = get_collection()
    res = col.query(query_embeddings=[q_vec], n_results=TOP_K)
    docs = res["documents"][0]

    # Apply reranking
    reranked = reranker.rerank(query, docs, top_k=FINAL_K)

    # Store in cache   
    cache.set(query, {"docs": reranked})
    return reranked

# ---------------- GENERATE ----------------
def generate_answer(query, docs):
    context = "\n\n".join(docs)
    messages = [{"role": "system", "content": BASE_PROMPT}] + FEW_SHOT + [
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]
    resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages, temperature=0.2)
    return resp.choices[0].message.content.strip()

# ---------------- MAIN ----------------
if __name__ == "__main__":
    col = get_collection()
    if col.count() == 0:
        build_vector_db(PDF_PATH)

    cache = SQLiteCache()
    reranker = Reranker()

    for query in DEFAULT_QUERIES:
        print("\n" + "=" * 80)
        print("Query: ", query)

        docs = search(query, cache)
        print("\n Top Retrieved Chunks: ")
        for i, d in enumerate(docs, 1):
            print(f"\n--- Chunk {i} ---\n{d[:500]}")

        ans = generate_answer(query, docs)
        print("\n Final Answer: \n", ans)
        print("\n" + "=" * 80)