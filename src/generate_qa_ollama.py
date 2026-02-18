import json
import csv
import re
import sys
import requests
from pathlib import Path
from typing import List, Dict, Any


# ----------------------------
# Ollama call
# ----------------------------
def ollama_generate(url: str, model: str, prompt: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(url, json=payload, timeout=300)
    r.raise_for_status()
    data = r.json()
    return (data.get("response") or "").strip()


# ----------------------------
# Robust JSON extractor
# ----------------------------
def extract_json_array(text: str) -> List[Dict[str, Any]]:
    """
    Try to pull the first JSON array from text.
    Handles messy outputs by searching for [...]. This is best-effort.
    """
    m = re.search(r"\[\s*\{.*?\}\s*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


# ----------------------------
# Prompt builder
# ----------------------------
def build_prompt(chunk_text: str, n: int) -> str:
    return f"""
You are generating a fine-tuning dataset for a technical assistant.

Rules:
- Use ONLY the information in the CONTEXT.
- If answer is not explicitly in CONTEXT, set answer: "I don't know based on the provided content."
- Questions must be specific and technical, not generic.
- Return ONLY valid JSON (no markdown, no extra text).

Return JSON array with exactly {n} items, each item:
{{
  "question": "...",
  "answer": "...",
  "supporting_quote": "a short exact quote from the context"
}}

CONTEXT:
{chunk_text}
""".strip()


# ----------------------------
# User confirmation
# ----------------------------
def ask_yes_no(msg: str) -> bool:
    ans = input(msg).strip().lower()
    return ans in {"y", "yes"}


# ----------------------------
# Normalize chunk formats
# ----------------------------
def normalize_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Supports BOTH formats:

    Format 1 (yours):
      { "doc_id", "chunk_id", "text", "source": {"file","page_start","page_end"} }

    Format 2 (old):
      { "id", "text", "source_file", "heading_path" }
    """
    text = (chunk.get("text") or "").strip()

    # If already has 'id', keep it
    if "id" in chunk and chunk["id"]:
        cid = str(chunk["id"])
        source_file = chunk.get("source_file") or ""
        heading_path = chunk.get("heading_path") or ""
        source = chunk.get("source") or {}
        return {
            "id": cid,
            "text": text,
            "source_file": source_file,
            "heading_path": heading_path,
            "source": source,
            "doc_id": chunk.get("doc_id"),
            "chunk_id": chunk.get("chunk_id"),
        }

    # Otherwise build id from doc_id + chunk_id
    doc_id = chunk.get("doc_id") or ""
    chunk_id = chunk.get("chunk_id") or ""
    cid = f"{doc_id}::{chunk_id}".strip(":") or chunk_id or doc_id or "chunk"

    source = chunk.get("source") or {}
    # store source_file from source.file if present
    source_file = source.get("file") or chunk.get("source_file") or ""

    # build a useful heading_path
    # example: "DO-XYZ / pages 10-11"
    p1 = source.get("page_start")
    p2 = source.get("page_end")
    if p1 is not None and p2 is not None:
        heading_path = f"{doc_id} / pages {p1}-{p2}"
    else:
        heading_path = str(doc_id)

    return {
        "id": cid,
        "text": text,
        "source_file": source_file,
        "heading_path": heading_path,
        "source": source,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
    }


# ----------------------------
# Main pipeline
# ----------------------------
def generate_qa_from_chunks(
    chunks_jsonl: Path,
    out_jsonl: Path,
    out_csv: Path,
    ollama_url: str,
    ollama_model: str,
    qa_per_chunk: int = 5,
    max_chunks: int = 999999,
    write_csv: bool = True,
):
    # Ask user
    if not ask_yes_no("Generate Q/A pairs now? (y/n): "):
        print("❌ User said no. Exiting.")
        return

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    written = 0

    with chunks_jsonl.open("r", encoding="utf-8") as f_in, out_jsonl.open("w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in):
            if i >= max_chunks:
                break
            line = line.strip()
            if not line:
                continue

            chunk_raw = json.loads(line)
            chunk = normalize_chunk(chunk_raw)

            ctx = chunk["text"]
            if not ctx:
                continue

            prompt = build_prompt(ctx, qa_per_chunk)
            raw = ollama_generate(ollama_url, ollama_model, prompt)
            qa_list = extract_json_array(raw)

            if not qa_list:
                continue

            for j, qa in enumerate(qa_list):
                q = (qa.get("question") or "").strip()
                a = (qa.get("answer") or "").strip()
                quote = (qa.get("supporting_quote") or "").strip()

                if not q or not a:
                    continue

                rec = {
                    "id": f"{chunk['id']}__qa{j:02d}",
                    "source_file": chunk.get("source_file", ""),
                    "heading_path": chunk.get("heading_path", ""),
                    "instruction": "Answer the question strictly using the provided context.",
                    "input": f"Context:\n{ctx}\n\nQuestion:\n{q}",
                    "output": a,
                    "supporting_quote": quote,
                    "meta": {
                        "doc_id": chunk.get("doc_id", ""),
                        "chunk_id": chunk.get("chunk_id", ""),
                        "source": chunk.get("source", {}),
                    },
                }

                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

                csv_rows.append({
                    "id": rec["id"],
                    "source_file": rec["source_file"],
                    "heading_path": rec["heading_path"],
                    "question": q,
                    "answer": a,
                    "supporting_quote": quote
                })

    if write_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=["id","source_file","heading_path","question","answer","supporting_quote"])
            w.writeheader()
            w.writerows(csv_rows)

    print(f"✅ QA done. Total QAs written: {written}")


if __name__ == "__main__":
    # Example CLI usage defaults
    chunks = Path("data/raw_passages.jsonl")
    outj = Path("out/final_sft.jsonl")
    outc = Path("out/final_sft.csv")

    # Update these
    OLLAMA_URL = "http://localhost:11434/api/generate"
    OLLAMA_MODEL = "qwen2.5:7b-instruct"

    generate_qa_from_chunks(
        chunks_jsonl=chunks,
        out_jsonl=outj,
        out_csv=outc,
        ollama_url=OLLAMA_URL,
        ollama_model=OLLAMA_MODEL,
        qa_per_chunk=5,
        max_chunks=200,
        write_csv=True
    )
