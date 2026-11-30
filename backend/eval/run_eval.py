"""
RAG evaluation: retrieval hit-rate + latency.

Ingests a small corpus into a throwaway Qdrant collection, then for each Q&A pair:
  * retrieval  -- embeds the question and searches; a "hit@k" means one of the top-k
                  chunks contains the gold `evidence` string (case-insensitive).
                  Also reports MRR (mean reciprocal rank of the first hit).
  * generation -- runs the full QueryService.stream_answer (CRAG included if enabled)
                  and records time-to-first-token and total latency, and whether the
                  answer contains `answer_contains`. Unanswerable questions pass if the
                  assistant declines ("couldn't find").

Usage (from backend/, with .env filled in):
    python -m eval.run_eval                    # full run
    python -m eval.run_eval --no-generate      # retrieval only (embeddings + Qdrant, no LLM calls)
    python -m eval.run_eval --chunk-size 2000  # use production chunking

The eval collection is dropped afterwards (use --keep to inspect it).
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from app.clients import ClientManager
from app.config import get_settings
from app.repositories.vector_store import VectorStoreRepository
from app.services.ingest import IngestService
from app.services.query import QueryService

HERE = Path(__file__).parent
KS = (1, 3, 6)


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def summarize(label: str, ms: list[float]) -> str:
    return (
        f"{label:<22} p50={statistics.median(ms):7.0f}  "
        f"p95={pct(ms, 0.95):7.0f}  mean={statistics.fmean(ms):7.0f}  (ms, n={len(ms)})"
    )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus")
    ap.add_argument("--qa", type=Path, default=HERE / "qa.json")
    ap.add_argument("--chunk-size", type=int, default=500,
                    help="Eval default is small so top-k is a real test on a tiny corpus.")
    ap.add_argument("--chunk-overlap", type=int, default=50)
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    base = get_settings()
    settings = base.model_copy(update={
        "COLLECTION_NAME": f"{base.COLLECTION_NAME}_eval",
        "CHUNK_SIZE": args.chunk_size,
        "CHUNK_OVERLAP": args.chunk_overlap,
        "TOP_K": max(KS),
    })
    qa = json.loads(args.qa.read_text(encoding="utf-8"))

    clients = ClientManager(settings)
    store = VectorStoreRepository(clients.qdrant, settings)
    ingest = IngestService(clients.openai, store, settings)
    query = QueryService(clients.openai, store, settings)

    try:
        # Fresh collection so repeated runs don't accumulate duplicate chunks.
        existing = {c.name for c in (await clients.qdrant.get_collections()).collections}
        if settings.COLLECTION_NAME in existing:
            await clients.qdrant.delete_collection(settings.COLLECTION_NAME)

        n_chunks = 0
        for f in sorted(args.corpus.glob("*")):
            if f.suffix.lstrip(".").lower() in settings.ALLOWED_EXTENSIONS:
                info = await ingest.ingest_file(f.read_bytes(), f.name)
                n_chunks += info["chunks"]
        print(f"Ingested corpus: {n_chunks} chunks (size={args.chunk_size}, overlap={args.chunk_overlap})")
        print(f"Models: embed={settings.EMBEDDING_MODEL}  llm={settings.LLM_MODEL}  CRAG={settings.ENABLE_CRAG}\n")

        embed_ms, search_ms, ttft_ms, total_ms = [], [], [], []
        ranks: list[int | None] = []
        answer_ok: list[bool] = []
        rows = []

        for item in qa:
            q = item["question"]
            unanswerable = item.get("unanswerable", False)

            t0 = time.perf_counter()
            vec = await query._embed_query(q)
            t1 = time.perf_counter()
            chunks = await store.search(vec, top_k=max(KS))
            t2 = time.perf_counter()
            embed_ms.append((t1 - t0) * 1000)
            search_ms.append((t2 - t1) * 1000)

            rank = None
            if not unanswerable:
                gold = item["evidence"].lower()
                rank = next((i for i, c in enumerate(chunks, 1) if gold in c["text"].lower()), None)
                ranks.append(rank)

            ans_pass = None
            if not args.no_generate:
                t0 = time.perf_counter()
                first = None
                parts = []
                async for tok in query.stream_answer(q):
                    if first is None:
                        first = time.perf_counter()
                    parts.append(tok)
                end = time.perf_counter()
                answer = "".join(parts)
                ttft_ms.append(((first or end) - t0) * 1000)
                total_ms.append((end - t0) * 1000)
                if unanswerable:
                    low = answer.lower()
                    ans_pass = "couldn't find" in low or "could not find" in low
                else:
                    ans_pass = item["answer_contains"].lower() in answer.lower()
                    answer_ok.append(ans_pass)

            rows.append((q, "n/a" if unanswerable else (f"rank {rank}" if rank else "MISS"), ans_pass, unanswerable))

        print(f"{'question':<70} {'retrieval':<9} answer")
        for q, r, a, _ in rows:
            a_s = "-" if a is None else ("ok" if a else "FAIL")
            print(f"{q[:68]:<70} {r:<9} {a_s}")

        n = len(ranks)
        print("\n== Retrieval ==")
        for k in KS:
            hits = sum(1 for r in ranks if r is not None and r <= k)
            print(f"hit@{k}: {hits}/{n} = {hits / n:.0%}")
        mrr = statistics.fmean([1 / r if r else 0 for r in ranks])
        print(f"MRR:   {mrr:.3f}")

        if not args.no_generate:
            print(f"\n== Answers ==\nkey fact present: {sum(answer_ok)}/{len(answer_ok)}")
            unans = [a for _, _, a, u in rows if u]
            if unans:
                print(f"correctly declined unanswerable: {sum(bool(a) for a in unans)}/{len(unans)}")

        print("\n== Latency ==")
        print(summarize("query embedding", embed_ms))
        print(summarize("vector search", search_ms))
        if total_ms:
            print(summarize("time to first token", ttft_ms))
            print(summarize("end-to-end answer", total_ms))

        out = {
            "config": {"chunk_size": args.chunk_size, "chunks": n_chunks,
                       "embedding_model": settings.EMBEDDING_MODEL, "llm_model": settings.LLM_MODEL,
                       "crag": settings.ENABLE_CRAG},
            "hit_rate": {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS},
            "mrr": mrr,
            "latency_ms_p50": {"embed": statistics.median(embed_ms), "search": statistics.median(search_ms),
                               **({"ttft": statistics.median(ttft_ms), "total": statistics.median(total_ms)}
                                  if total_ms else {})},
        }
        (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWrote {HERE / 'results.json'}")
    finally:
        if not args.keep:
            try:
                await clients.qdrant.delete_collection(settings.COLLECTION_NAME)
            except Exception:
                pass
        await clients.close()


if __name__ == "__main__":
    asyncio.run(main())
