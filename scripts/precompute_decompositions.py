"""Pre-compute LLM decompositions for all queries.

For each query in data/queries.csv, calls parse_user_request → list of
{pos, neg, mustsee, type} dicts. Saves to data/decompositions.parquet.

Hours are NOT computed here — they're derived from GT route at load time
(target_time_h = target_distance_m / 4000 + target_n_pois * 0.25).
The get_hours LLM call only used in interactive inference mode.

Idempotent: skips queries already in the parquet with status='ok'.
Parallel: uses asyncio with N concurrent requests to OpenRouter.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

from ttdp.itinera.utils.all_en_prompts import process_input_prompt

load_dotenv()

# -----------------------------
# Config
# -----------------------------
MODEL = "anthropic/claude-haiku-4.5"
QUERIES_PATH = Path("data/queries.csv")
OUTPUT_PATH = Path("data/decompositions.parquet")
CONCURRENCY = 20  # parallel requests to OpenRouter
MAX_RETRIES = 3
TIMEOUT_SEC = 60

# -----------------------------
# Helpers
# -----------------------------
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", re.DOTALL)


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


def _parse_decomp_response(raw: str) -> list[dict] | None:
    """Parse JSON list of subrequests. Returns None on failure."""
    raw = _strip_fences(raw).replace("'", '"')
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        # Regex fallback to find outer [...]
        m = re.search(r"\[(.*)\]", raw, re.DOTALL)
        if m:
            try:
                return json.loads("[" + m.group(1) + "]")
            except Exception:
                return None
    return None


def _flatten_decomp(decomp: list[dict]) -> dict:
    """Convert raw decomposition list into per-field flattened lists.

    Mirrors what ItiNera.parse_user_input does, returns a dict of fields.
    """
    must_see, itinerary_pos, itinerary_neg = [], [], []
    pos_strings, neg_strings = [], []
    start_poi, end_poi = None, None

    for req in decomp:
        req_type = req.get("type") or "location"
        pos = req.get("pos")
        neg = req.get("neg")
        mustsee = req.get("mustsee", False)

        if req_type == "itinerary":
            if pos:
                itinerary_pos.append(pos)
            if neg:
                itinerary_neg.append(neg)
        elif req_type in ("location", "starting point", "ending point"):
            if mustsee and pos:
                must_see.append(pos)
            if pos:
                pos_strings.append(pos)
            neg_strings.append(neg)
            if req_type == "starting point":
                start_poi = pos
            elif req_type == "ending point":
                end_poi = pos

    return {
        "subreqs": decomp,
        "pos_strings": pos_strings,
        "neg_strings": neg_strings,
        "itinerary_pos": itinerary_pos,
        "itinerary_neg": itinerary_neg,
        "must_see_names": must_see,
        "start_poi_name": start_poi,
        "end_poi_name": end_poi,
        "n_subreqs_poi_level": len(pos_strings),
    }


def _empty_fields() -> dict:
    return {
        "subreqs": [],
        "pos_strings": [],
        "neg_strings": [],
        "itinerary_pos": [],
        "itinerary_neg": [],
        "must_see_names": [],
        "start_poi_name": None,
        "end_poi_name": None,
        "n_subreqs_poi_level": 0,
    }


# -----------------------------
# Single query worker
# -----------------------------
async def process_query(
    client: AsyncOpenAI,
    query_id: int,
    query_text: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Returns a dict with parquet-ready columns for one query."""
    async with semaphore:
        msg = [{"role": "user", "content": process_input_prompt(user_input=query_text)}]
        raw = None
        decomp = None
        last_err = None

        for attempt in range(MAX_RETRIES):
            try:
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=msg,
                    temperature=0,
                    timeout=TIMEOUT_SEC,
                )
                raw = resp.choices[0].message.content
                decomp = _parse_decomp_response(raw)
                if decomp is not None:
                    break
            except Exception as e:
                last_err = str(e)
                await asyncio.sleep(1 + attempt)

        if decomp is None:
            return {
                "query_id": query_id,
                "status": "failed_parse" if raw else "failed_api",
                "raw_response": raw or last_err,
                **_empty_fields(),
            }

        flat = _flatten_decomp(decomp)
        return {
            "query_id": query_id,
            "status": "ok",
            "raw_response": raw,
            **flat,
        }


# -----------------------------
# Main
# -----------------------------
async def main():
    queries_df = pd.read_csv(QUERIES_PATH)
    print(f"Total queries in dataset: {len(queries_df)}")

    # Resume: skip already-OK queries
    existing_df = pd.DataFrame()
    if OUTPUT_PATH.exists():
        existing_df = pd.read_parquet(OUTPUT_PATH)
        ok_ids = set(existing_df[existing_df["status"] == "ok"]["query_id"].tolist())
        print(f"Existing in parquet: {len(existing_df)} ({len(ok_ids)} ok)")
        queries_to_process = queries_df[~queries_df["query_id"].isin(ok_ids)]
    else:
        queries_to_process = queries_df

    print(f"To process: {len(queries_to_process)}")
    if len(queries_to_process) == 0:
        print("Nothing to do.")
        return

    client = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )
    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [
        process_query(client, int(row.query_id), row.query, semaphore)
        for row in queries_to_process.itertuples(index=False)
    ]

    print(f"Running {len(tasks)} queries with concurrency={CONCURRENCY}...")
    t0 = time.time()
    results = []

    for coro in tqdm.as_completed(tasks, total=len(tasks)):
        result = await coro
        results.append(result)
        if len(results) % 100 == 0:
            _flush(results, existing_df)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s ({len(results) / elapsed:.1f} q/s)")

    _flush(results, existing_df)

    final_df = pd.read_parquet(OUTPUT_PATH)
    print("\nFinal status counts:")
    for status, count in final_df["status"].value_counts().items():
        print(f"  {status}: {count}")


def _flush(results: list[dict], existing_df: pd.DataFrame):
    new_df = pd.DataFrame(results)
    if len(existing_df) > 0:
        existing_filtered = existing_df[~existing_df["query_id"].isin(new_df["query_id"])]
        combined = pd.concat([existing_filtered, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_parquet(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    asyncio.run(main())