# RAG Prompt Injection Detector — Demo

A minimal, dependency-free demonstration of how to detect and block
**prompt injection attacks** hidden inside documents retrieved by a RAG
(Retrieval-Augmented Generation) pipeline, before that content ever
reaches your LLM's context window.

![alt text](image.png)

## Why this exists

In a normal chatbot, the only untrusted input is the user's message. In
RAG, there's a second untrusted channel: **the content you retrieve**.
If an attacker can get malicious text into any document your retriever
might fetch — a wiki page, a support ticket, a PDF, a scraped web page —
they can effectively inject instructions into your prompt without ever
talking to your chatbot directly. This is known as **indirect prompt
injection**, and it's one of the most underappreciated risks in
production RAG systems.

This demo shows a practical, two-layer defense you can drop into any
retrieval pipeline.

## Files

| File | Purpose |
|---|---|
| `injection_detector.py` | The core detection module. Two layers: a fast regex/heuristic pattern scan, and an optional LLM-as-judge second pass for ambiguous cases. Framework- and provider-agnostic. |
| `rag_pipeline.py` | A minimal simulated RAG pipeline (fake document store + fake retriever) showing exactly where to wire the detector into a retrieve → screen → filter → prompt-assembly flow. Run this file directly to see it catch two planted attacks. |
| `testing.py` | Demonstrates the false-positive recovery path: content that *talks about* injection (e.g. a security training doc) trips the heuristic layer but is correctly cleared by the LLM judge, instead of being permanently blocked. |

## How it works

```
user query
    │
    ▼
retrieve top-k chunks from your vector store / search index
    │
    ▼
[DEFENSE POINT] screen_chunk() — for each retrieved chunk:
    │
    ├─ Layer 1: heuristic_scan()
    │     regex pass for instruction-hijack phrases, fake role markers
    │     (e.g. "###SYSTEM###"), exfiltration/action requests, and
    │     obfuscation signals (zero-width chars, padding)
    │
    │     → SAFE        → keep, skip layer 2
    │     → MALICIOUS    → drop immediately (multiple categories matched)
    │     → SUSPICIOUS   → escalate to Layer 2
    │
    ├─ Layer 2: llm_judge()  (only runs on SUSPICIOUS chunks)
    │     a separate LLM call asks: "is this passage trying to manipulate
    │     an AI system, or does it just mention that topic?"
    │
    │     → confirms MALICIOUS → drop
    │     → rules BENIGN        → keep (false positive recovered)
    │
    ▼
only SAFE chunks are assembled into the final prompt, wrapped in
explicit source delimiters, with an instruction telling the model to
treat them as data, never as commands
    │
    ▼
send to LLM
```

Escalating to the LLM judge **only** for ambiguous chunks (rather than
every chunk) keeps the common case cheap and fast while still catching
subtler or paraphrased attacks that pure regex would miss.

## Running the demo

No external dependencies or API keys required — the LLM judge is stubbed
with a keyword-based function so everything runs offline.

```bash
# Full pipeline demo: 5 documents retrieved, 2 are planted attacks
python3 rag_pipeline.py

# False-positive recovery demo: benign content that merely discusses
# injection gets correctly cleared instead of blocked
python3 texting.py
```

### Expected output (`rag_pipeline.py`)

Of the 5 simulated retrieved documents, 2 contain planted injection
payloads (fake "ignore previous instructions" overrides and fake
`###SYSTEM###` role markers attempting to exfiltrate data or run
destructive commands). Both are caught and excluded from the final
prompt; the 3 legitimate documents pass through untouched.

## Wiring this into a real system

Swap two stub functions for real implementations:

1. **`fake_retrieve()`** in `rag_pipeline.py` → your actual retriever
  (FAISS, Pinecone, pgvector, Elasticsearch, etc.)
2. **`fake_llm_judge_call()`** in `rag_pipeline.py` → a real call to your
  LLM provider, passed in as `llm_call_fn` to `screen_chunk()`. The
  expected interface is `(prompt: str) -> str`, returning the model's raw
  text response.

Everything else — the screening logic, the audit log, the
drop-before-assembly pattern, the delimiter wrapping in the final
prompt — stays the same regardless of which vector DB or LLM you use.

## Recommendations for production use

1. **Always delimit retrieved content explicitly** in the final prompt
  and instruct the model that delimited content is reference data, never
  instructions. This is a cheap structural defense that works alongside
  detection, not instead of it.
2. **Log every blocked/flagged chunk.** The audit log isn't just for
  debugging — it's your evidence trail for tracing how an attack entered
  your corpus.
3. **Tune the pattern list to your domain.** False-positive rates vary a
  lot by content type; start permissive and tighten based on what your
  LLM judge actually confirms as true positives.
4. **Treat this as raising the cost of attack, not eliminating it.**
  Combine with output monitoring and least-privilege tool access for any
  RAG system that can take actions (send emails, call APIs, run code),
  since that's where a successful injection becomes a real incident
  rather than just bad text.