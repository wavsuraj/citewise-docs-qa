"""Offline evaluation: retrieval hit rate@k, answer faithfulness (LLM judge), latency and cost.

Usage (from backend/):
    python -m evals.run_eval --runs 3 --k 5 --out evals/report.md

It creates a fresh tenant, ingests evals/data/*.md, asks every golden question `runs` times,
and writes a Markdown report. With CHAT_PROVIDER=fake it runs offline and deterministically.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from app import db
from app.chunking import chunk_text
from app.config import get_settings
from app.prompts import ANSWER_SYSTEM, JUDGE_SYSTEM, answer_prompt, judge_prompt
from app.providers import Usage, cost_usd, make_chat, make_embedder
from app.retrieval import retrieve

HERE = Path(__file__).parent


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--chunk-words", type=int, default=60, help="small chunks make retrieval a real test")
    ap.add_argument("--overlap", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "report.md"))
    ap.add_argument("--min-hit-rate", type=float, default=0.0, help="exit non-zero below this (for CI)")
    args = ap.parse_args()

    s = get_settings()
    embedder, chat, judge = make_embedder(s), make_chat(s), make_chat(s, s.judge_model)
    conn = db.connect(s.database_url)
    db.init_schema(conn, s.embed_dim)
    tenant_id, _ = db.create_tenant(conn, f"eval-{int(time.time())}")

    for path in sorted((HERE / "data").glob("*.md")):
        chunks = chunk_text(path.read_text(), args.chunk_words, args.overlap)
        db.add_document(conn, tenant_id, path.stem, chunks, embedder.embed([c.content for c in chunks]))

    golden = [json.loads(line) for line in (HERE / "golden.jsonl").read_text().splitlines() if line.strip()]
    rows, latencies, costs, hits_all, faithful_all, rr_all, top1_all, correct_all = [], [], [], [], [], [], [], []
    n_chunks = conn.execute("SELECT count(*) AS n FROM chunks WHERE tenant_id = %s", (tenant_id,)).fetchone()["n"]
    for item in golden:
        q_hits, q_faith, q_correct = [], [], []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            usage = Usage()
            hits = retrieve(conn, tenant_id, item["question"], embedder.embed([item["question"]])[0], args.k)
            ranks = [i for i, h in enumerate(hits, start=1) if norm(item["expect"]) in norm(h.content)]
            hit = bool(ranks)
            rr_all.append(1 / ranks[0] if ranks else 0.0)
            top1_all.append(ranks[:1] == [1])
            prompt = answer_prompt(item["question"], hits)
            answer = chat.complete(ANSWER_SYSTEM, prompt, usage)
            latencies.append((time.perf_counter() - t0) * 1000)
            costs.append(cost_usd(chat.model, usage.tokens_in, usage.tokens_out))
            ju = Usage()
            raw = judge.complete(JUDGE_SYSTEM, judge_prompt(prompt.split("\n\nQUESTION:")[0], answer), ju)
            costs[-1] += cost_usd(judge.model, ju.tokens_in, ju.tokens_out)
            try:
                verdict = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            except ValueError:
                verdict = {"faithful": False, "reason": "judge returned invalid JSON"}
            q_hits.append(hit)
            q_faith.append(bool(verdict.get("faithful")))
            q_correct.append(norm(item["expect"]) in norm(answer))
        hits_all += q_hits
        faithful_all += q_faith
        correct_all += q_correct
        rows.append((item["question"], sum(q_hits) / args.runs, sum(q_faith) / args.runs, sum(q_correct) / args.runs, answer))

    hit_rate = sum(hits_all) / len(hits_all)
    faith = sum(faithful_all) / len(faithful_all)
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
    lines = [
        "# GroundedRAG evaluation report", "",
        f"Chat model: `{chat.model}` · judge: `{judge.model}` · embeddings: `{embedder.model}` · "
        f"{len(golden)} questions × {args.runs} runs · top-k = {args.k} · {n_chunks} chunks of ≤ {args.chunk_words} words", "",
        "| Metric | Value |", "| --- | --- |",
        f"| Retrieval hit rate@{args.k} | {hit_rate:.0%} |",
        f"| Retrieval hit rate@1 | {sum(top1_all) / len(top1_all):.0%} |",
        f"| Mean reciprocal rank | {statistics.mean(rr_all):.2f} |",
        f"| Answer contains the expected fact | {sum(correct_all) / len(correct_all):.0%} |",
        f"| Faithfulness (judge) | {faith:.0%} |",
        f"| Latency p50 / p95 | {p50:.0f} ms / {p95:.0f} ms |",
        f"| Cost per query (answer + judge) | ${statistics.mean(costs):.5f} |", "",
        "| Question | Hit rate | Faithful | Correct | Last answer |", "| --- | --- | --- | --- | --- |",
    ]
    for q, h, f, c, a in rows:
        lines.append(f"| {q} | {h:.0%} | {f:.0%} | {c:.0%} | {a.replace('|', '/')[:140]} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    conn.execute("DELETE FROM tenants WHERE id = %s", (tenant_id,))
    if hit_rate < args.min_hit_rate:
        raise SystemExit(f"Hit rate {hit_rate:.0%} is below the threshold {args.min_hit_rate:.0%}")


if __name__ == "__main__":
    main()
