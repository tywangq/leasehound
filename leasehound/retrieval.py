"""Shared retrieval layer: fetch statute chunks from Chroma, configurably refined.

Both query modes sit on top of this module — answer.py (ask mode) and scan.py
(scan mode) — as does the ablation suite. Model names and shared clients live
here so there is exactly one place to swap them.

Every refinement stage is a switch so the ablation study can turn them on one
at a time:

    PipelineConfig(collection="wa_reference_naive", dual_query=False,
                   grader=False, rerank=False)          # ablation row 1 (baseline)
    PipelineConfig()                                    # full pipeline (row 6)
"""

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import litellm
from chromadb import PersistentClient
from dotenv import load_dotenv
from litellm import completion as _litellm_completion
from openai import OpenAI
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
)

from leasehound import bm25

load_dotenv(override=True)

# Any litellm model id works — e.g. "ollama/llama3.1" for fully local inference.
# 2026-12-19: moved from gpt-4.1-nano / gpt-4.1-mini to gpt-6-luna, OpenAI's recommended
# replacement for the GPT-4.x family. gpt-4.1-nano was already shut off (every utility call
# failed) and gpt-4.1-mini retires on 2027-01-14. The published evaluation numbers were
# measured on gpt-4.1-mini; evaluation/README.md says which ones were re-run on Luna.
UTILITY_MODEL = os.getenv("LEASEHOUND_UTILITY_MODEL", "openai/gpt-6-luna")  # rewrite/grade/rerank/chunking
GENERATION_MODEL = os.getenv("LEASEHOUND_GENERATION_MODEL", "openai/gpt-6-luna")  # answers and verdicts

# GPT-5/6 models reason before answering unless told not to. OpenAI's migration guide for
# GPT-4.x workloads says to start at reasoning effort "none", and it matters twice here:
# it keeps calls as fast and cheap as the 4.x ones were, and it is what makes temperature=0
# legal — at any other effort these models accept only the default temperature of 1, and the
# verdict calls rely on temperature=0 for repeatable classifications. It is sent as a named
# argument because that is what litellm checks temperature against: a reasoning_effort hidden
# in extra_body is ignored, and temperature=0 is then refused as if reasoning were on. The
# allowed_openai_params entry is for litellm releases that predate gpt-6-luna and reject the
# named argument without it (1.95, the locked version until 2026-12-19, did); the locked
# release and the newer ones the eval workflow installs know the model and accept it either
# way. Set LEASEHOUND_REASONING_EFFORT to "low"/"medium" to trade cost for depth, or
# to "" to send nothing (e.g. for a provider that has no such setting).
REASONING_EFFORT = os.getenv("LEASEHOUND_REASONING_EFFORT", "none")


def _is_reasoning_model(model: str) -> bool:
    return bool(re.search(r"(^|/)(gpt-5|gpt-6|o\d)", model or ""))


def completion(*args, **kwargs):
    """litellm.completion, plus the reasoning-effort setting above for GPT-5/6 models.

    Every LLM call in the project goes through this so the setting cannot be forgotten on
    one call site; other models pass through untouched.
    """
    model = kwargs.get("model") or (args[0] if args else "")
    if REASONING_EFFORT and _is_reasoning_model(model):
        kwargs.setdefault("reasoning_effort", REASONING_EFFORT)
        allowed = list(kwargs.get("allowed_openai_params") or [])
        if "reasoning_effort" not in allowed:
            allowed.append("reasoning_effort")
        kwargs["allowed_openai_params"] = allowed
        if kwargs["reasoning_effort"] != "none":
            # With reasoning on, these models only accept the default temperature.
            kwargs.pop("temperature", None)
    return _litellm_completion(*args, **kwargs)

EMBEDDING_MODEL = os.getenv("LEASEHOUND_EMBEDDING_MODEL", "text-embedding-3-large")
DB_PATH = str(Path(__file__).parent.parent / "vector_db")

# litellm's default request timeout is 6000 SECONDS — 100 minutes, which is not a
# timeout so much as the absence of one. Under the retry policy below that compounds:
# five attempts against a provider that accepts a connection and then stalls would hold
# a worker for most of a working day, and on a scan that means one of eight threads
# gone while the visitor watches a clause counter that will never advance.
#
# 120s is far outside anything observed here — a whole 15-clause scan has a p50 of 9.3s
# and a p95 of 15.8s, so a single call taking two minutes is already pathological — and
# still leaves room for the slowest legitimate call in the project, which is ingestion
# chunking a long statute section into structured output.
REQUEST_TIMEOUT_SECONDS = 120
litellm.request_timeout = REQUEST_TIMEOUT_SECONDS

# One retry policy for every LLM/API call. Bounded — without a stop, a
# persistent failure (revoked key, exhausted quota) retries forever and the
# UI event waiting on it hangs. reraise hands callers the real error instead
# of tenacity's RetryError wrapper.
#
# Two stops, not one. stop_after_attempt bounds the number of calls; it does not bound
# the TIME, because the waits between attempts are exponential and add up to 150s of
# pure sleeping before the fifth try even starts. A caller that has been waiting five
# minutes does not care that the fifth attempt is still owed to it — Cloud Run will
# have timed the request out from underneath it anyway. Whichever limit trips first wins.
RETRY_BUDGET_SECONDS = 300


class Refused(Exception):
    """A deliberate refusal, not a transient failure. Never retried.

    The policy below retries on any exception, which is what you want for a provider
    hiccup and precisely wrong for a decision: an input over a size limit is over it
    on the fifth attempt too, and the exponential waits would spend 150 seconds of
    pure sleeping to deliver a verdict that was available immediately — holding a
    queue slot on a one-instance deployment the whole time, which is how a refusal
    becomes more expensive than the thing it refused.

    Lives here, next to the policy it exempts itself from, because the refusals that
    subclass it are raised in modules this one must not import.
    """


llm_retry = retry(
    wait=wait_exponential(multiplier=1, min=10, max=240),
    stop=stop_after_attempt(5) | stop_after_delay(RETRY_BUDGET_SECONDS),
    retry=retry_if_not_exception_type(Refused),
    reraise=True,
)
openai = OpenAI(timeout=REQUEST_TIMEOUT_SECONDS)

# The Chroma client is created lazily: ingest worker processes import this
# module for Result/constants and must not each open the database. The lock
# keeps parallel scan threads from racing to create it on first use.
_chroma = None
_chroma_lock = threading.Lock()


def _get_collection(name: str):
    global _chroma
    with _chroma_lock:
        if _chroma is None:
            _chroma = PersistentClient(path=DB_PATH)
    return _chroma.get_collection(name)


@dataclass
class PipelineConfig:
    collection: str = "wa_reference"
    dual_query: bool = True
    grader: bool = True
    rerank: bool = True
    # Lexical channel merged into the dense results (see bm25.py). Off by
    # default so every existing ablation row keeps meaning what it measured.
    bm25: bool = False
    # Hand the judge every chunk of a retrieved section, not just the chunk that
    # matched. Off by default until measured (see eval_scan_retrieval.py).
    section_completion: bool = False
    retrieval_k: int = 20
    final_k: int = 10


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(description="Chunk ids from most to least relevant")


class Sufficiency(BaseModel):
    sufficient: bool = Field(description="Whether the excerpts can fully answer the question")


# Every stage below takes an optional meter, the same way scan.py's judge and gate
# do. Without it the only way to price ask mode was to monkeypatch this module from
# a script — which is exactly how the published figure came to miss a call: the
# script reached past answer_question straight into fetch_context, so the router
# that decides whether retrieval runs at all was never counted.
@llm_retry
def rewrite_query(question: str, history: list | None = None, angle: str = "specific",
                  meter=None) -> str:
    instruction = {
        "specific": "Rewrite as a short, specific search query most likely to surface "
        "relevant statute text. Focus on the concrete details.",
        "statutory": "Rewrite using formal landlord-tenant statutory vocabulary "
        "(e.g. 'rental agreement', 'prohibited provision', 'security deposit', "
        "'notice to enter') so it matches legal language.",
    }[angle]
    message = f"""
You help retrieve sections of a state landlord-tenant law to answer a tenant's question.

Conversation so far:
{history or "(none)"}

Tenant's question:
{question}

{instruction}
Respond ONLY with the query text, nothing else.
"""
    response = completion(model=UTILITY_MODEL, messages=[{"role": "system", "content": message}])
    if meter is not None:
        meter.add_completion(response)
    return response.choices[0].message.content


# How deep each channel looks before the RRF merge, when the merge would
# otherwise see less than this. Measured, not guessed: for the exculpation
# clause that motivated hybrid retrieval, the governing section sits at rank 15
# in the dense channel and rank 8 in the lexical one. Scan mode shows the judge
# six chunks — so merging two six-deep lists would discard, before the merge,
# the very chunk this stage exists to recover. Looking deeper is free: the
# embedding is one API call regardless of how many rows Chroma returns, BM25 is
# local, and the merge is truncated back to retrieval_k for the prompt.
HYBRID_CANDIDATES = 20


def candidate_k(config: PipelineConfig) -> int:
    return max(config.retrieval_k, HYBRID_CANDIDATES)


def bm25_search(query: str, config: PipelineConfig, k: int | None = None) -> list[Result]:
    """Lexical half of hybrid retrieval. No API call, so it costs latency only."""
    def load():
        stored = _get_collection(config.collection).get(
            include=["documents", "metadatas"]
        )
        return stored["documents"], stored["metadatas"]

    index = bm25.get_index(config.collection, load)
    return [
        Result(page_content=doc, metadata=meta)
        for doc, meta in index.search(query, k if k is not None else config.retrieval_k)
    ]


def fetch_unranked(query: str, config: PipelineConfig, meter=None) -> list[Result]:
    collection = _get_collection(config.collection)
    response = openai.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    if meter is not None:
        meter.add_embedding(response, EMBEDDING_MODEL)
    embedding = response.data[0].embedding
    depth = candidate_k(config) if config.bm25 else config.retrieval_k
    results = collection.query(query_embeddings=[embedding], n_results=depth)
    dense = [
        Result(page_content=doc, metadata=meta)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]
    if not config.bm25:
        return complete_sections(dense, config) if config.section_completion else dense
    lexical = bm25_search(query, config, k=depth)
    # Same RRF merge the dual-query stage uses, then truncated back to
    # retrieval_k — hybrid costs no extra prompt tokens and no extra API call.
    merged = merge_chunks(dense, lexical)[: config.retrieval_k]
    return complete_sections(merged, config) if config.section_completion else merged


# A section averages ~3.7 chunks, so completing every retrieved section would
# multiply the judge's prompt. Only the best few are expanded.
SECTIONS_TO_COMPLETE = 3


def chunk_order(chunk_id: str) -> int:
    """Ingest writes ids as `<state>-<n>` in document order, and the metadata
    carries no chunk index, so the id suffix is what puts a section back together
    in reading order."""
    tail = chunk_id.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def complete_sections(chunks: list[Result], config: PipelineConfig) -> list[Result]:
    """Replace the top sections' single hits with all of that section's chunks.

    Retrieving the right *section* is not the same as retrieving the rule: a
    section split across four chunks can surface the one chunk that does not
    contain the prohibition, and the judge — which may only cite what it is
    given — then correctly returns green for what it saw. That was the measured
    cause of the scanner's one missed violation. Handing over the whole section
    costs prompt tokens and no extra API call.
    """
    collection = _get_collection(config.collection)
    ordered: list[str] = []
    for chunk in chunks:
        section = chunk.metadata.get("section")
        if section and section not in ordered:
            ordered.append(section)
    completing = ordered[:SECTIONS_TO_COMPLETE]

    expanded: list[Result] = []
    for section in completing:
        got = collection.get(where={"section": section})
        siblings = sorted(zip(got["ids"], got["documents"], got["metadatas"]),
                          key=lambda row: chunk_order(row[0]))
        expanded += [Result(page_content=doc, metadata=meta) for _, doc, meta in siblings]
    # Sections past the cap keep whichever chunk retrieval actually chose.
    kept = [c for c in chunks if c.metadata.get("section") not in completing]
    return expanded + kept


def merge_chunks(*chunk_lists: list[Result], rrf_k: int = 60) -> list[Result]:
    """Reciprocal-rank-fusion merge: a chunk ranked high in ANY list surfaces early.

    A plain append would strand the second list's chunks below top-k, silently
    turning dual-query retrieval into a no-op whenever no reranker follows —
    which is exactly what the ablation study caught.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Result] = {}
    for chunks in chunk_lists:
        for rank, chunk in enumerate(chunks):
            key = chunk.page_content
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank + 1)
            first_seen.setdefault(key, chunk)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [first_seen[key] for key in ordered]


@llm_retry
def grade_context(question: str, chunks: list[Result], meter=None) -> bool:
    """CRAG-style self-grading: do the retrieved chunks actually cover the question?"""
    excerpts = "\n\n".join(chunk.page_content[:500] for chunk in chunks[:8])
    messages = [
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nRetrieved statute excerpts:\n{excerpts}\n\n"
            "Do these excerpts contain the information needed to answer the question?",
        }
    ]
    response = completion(model=UTILITY_MODEL, messages=messages, response_format=Sufficiency)
    if meter is not None:
        meter.add_completion(response)
    return Sufficiency.model_validate_json(response.choices[0].message.content).sufficient


@llm_retry
def rerank(question: str, chunks: list[Result], meter=None) -> list[Result]:
    system_prompt = (
        "You are a document re-ranker. Rank the provided chunks by relevance to the "
        "question, most relevant first. Reply only with the ranked chunk ids, "
        "including every id you were given."
    )
    user_prompt = f"Question:\n\n{question}\n\nChunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID {index + 1}:\n\n{chunk.page_content}\n\n"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=UTILITY_MODEL, messages=messages, response_format=RankOrder)
    if meter is not None:
        meter.add_completion(response)
    order = RankOrder.model_validate_json(response.choices[0].message.content).order
    return apply_rank_order(chunks, order)


def apply_rank_order(chunks: list[Result], order: list[int]) -> list[Result]:
    """Reorder by the model's ranking, keeping every chunk exactly once.

    The prompt asks for "every id you were given" and nothing made that true. The old
    one line — `[chunks[i-1] for i in order if 1 <= i <= len(chunks)]` — did two
    things silently when the model did not comply: an omitted id DROPPED that chunk,
    and a repeated id DUPLICATED one. Both land immediately before `chunks[:final_k]`,
    so a dropped chunk is lost recall and a duplicate is a wasted context slot, and
    neither leaves a trace.

    Unranked chunks go to the back in retrieval order rather than being discarded: the
    reranker declining to mention a chunk is not evidence against it, and dense
    similarity is a better fallback than nothing. This cannot rank worse than no
    reranker at all, which the old version could.
    """
    seen: set[int] = set()
    ranked = [chunks[i - 1] for i in order
              if 1 <= i <= len(chunks) and not (i in seen or seen.add(i))]
    return ranked + [c for i, c in enumerate(chunks, start=1) if i not in seen]


def fetch_context(question: str, config: PipelineConfig, history: list | None = None,
                  meter=None) -> list[Result]:
    chunks = fetch_unranked(question, config, meter)
    if config.dual_query:
        rewritten = rewrite_query(question, history, meter=meter)
        chunks = merge_chunks(chunks, fetch_unranked(rewritten, config, meter))
    if config.grader and not grade_context(question, chunks, meter):
        statutory = rewrite_query(question, history, angle="statutory", meter=meter)
        chunks = merge_chunks(chunks, fetch_unranked(statutory, config, meter))
    if config.rerank:
        chunks = rerank(question, chunks, meter)
    return chunks[: config.final_k]
