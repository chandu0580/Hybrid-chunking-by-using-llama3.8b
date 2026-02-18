import json
from pathlib import Path

from config import (
    INPUT_DIR, OUTPUT_DIR,
    CHUNK_MODE,
    TARGET_TOKENS, MAX_TOKENS, MIN_TOKENS,
    SEMANTIC_EMBED_MODEL, SEMANTIC_SIM_THRESHOLD, SEMANTIC_MAX_SENTENCES_PER_CHUNK,
    ENABLE_QA_GENERATION,
    OLLAMA_URL, OLLAMA_MODEL, QA_PER_CHUNK, MAX_CHUNKS_FOR_QA,
    WRITE_CSV
)

from docling_extract import convert_pdf_to_markdown
from clean_text import final_cleanup
from chunk_heading_paragraph import chunk_heading_paragraph
from chunk_heading_semantic import chunk_heading_semantic
from generate_qa_ollama import generate_qa_from_chunks


def run():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"❌ No PDFs found in: {INPUT_DIR.resolve()}")

    chunks_jsonl = OUTPUT_DIR / "chunks.jsonl"
    chunks_preview = OUTPUT_DIR / "chunks_preview.txt"

    total_chunks = 0
    previews = []

    with chunks_jsonl.open("w", encoding="utf-8") as out:
        for pdf in pdfs:
            print(f"[Docling] Converting: {pdf.name}")
            md = convert_pdf_to_markdown(pdf)
            md = final_cleanup(md)

            if CHUNK_MODE == "heading_paragraph":
                chunks = chunk_heading_paragraph(md, TARGET_TOKENS, MAX_TOKENS, MIN_TOKENS)
            elif CHUNK_MODE == "heading_semantic":
                chunks = chunk_heading_semantic(
                    md=md,
                    embed_model_name=SEMANTIC_EMBED_MODEL,
                    sim_threshold=SEMANTIC_SIM_THRESHOLD,
                    target_tokens=TARGET_TOKENS,
                    max_tokens=MAX_TOKENS,
                    min_tokens=MIN_TOKENS,
                    max_sentences_per_chunk=SEMANTIC_MAX_SENTENCES_PER_CHUNK
                )
            else:
                raise SystemExit(f"❌ Unknown CHUNK_MODE: {CHUNK_MODE}")

            for idx, c in enumerate(chunks):
                rec = {
                    "id": f"{pdf.stem}__{idx:05d}",
                    "source_file": pdf.name,
                    "heading_path": c.get("heading_path", ""),
                    "text": c["text"],
                    "tokens_est": c["tokens_est"],
                    "chunk_mode": CHUNK_MODE
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

            total_chunks += len(chunks)
            previews.append(f"\n\n===== {pdf.name} :: {len(chunks)} chunks :: mode={CHUNK_MODE} =====\n")
            for k, c in enumerate(chunks):
                previews.append(
                    f"\n--- chunk {k} ---\n{c['text']}\n"
    )

            

    chunks_preview.write_text("".join(previews), encoding="utf-8")

    print("\n✅ Chunking done")
    print(f"Chunks JSONL : {chunks_jsonl.resolve()}")
    print(f"Preview      : {chunks_preview.resolve()}")
    print(f"Total chunks : {total_chunks}")

    if ENABLE_QA_GENERATION:
        qa_jsonl = OUTPUT_DIR / "qa_sft.jsonl"
        qa_csv = OUTPUT_DIR / "qa.csv"
        print("\n[QA] Generating QA pairs via Ollama (offline)...")
        generate_qa_from_chunks(
            chunks_jsonl=chunks_jsonl,
            out_jsonl=qa_jsonl,
            out_csv=qa_csv,
            ollama_url=OLLAMA_URL,
            ollama_model=OLLAMA_MODEL,
            qa_per_chunk=QA_PER_CHUNK,
            max_chunks=MAX_CHUNKS_FOR_QA,
            write_csv=WRITE_CSV
        )
        print(f"QA JSONL : {qa_jsonl.resolve()}")
        if WRITE_CSV:
            print(f"QA CSV  : {qa_csv.resolve()}")


if __name__ == "__main__":
    run()
