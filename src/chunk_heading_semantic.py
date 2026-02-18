import re
from typing import List, Dict, Tuple, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)\s*$")


def tokenize_rough(s: str) -> int:
    # Rough estimate: ~4 chars/token
    return max(1, len(s) // 4)


def split_sentences(text: str) -> List[str]:
    """
    Simple sentence splitter + merge very short fragments into previous sentence.
    """
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    merged: List[str] = []
    for s in sents:
        if merged and len(s) < 25:
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


def chunk_heading_semantic(
    md: str,
    embed_model_name: str,
    sim_threshold: float,          # try 0.55–0.65 for bigger chunks
    target_tokens: int,            # “soft” target (won’t split unless topic shifts)
    max_tokens: int,               # hard cap
    min_tokens: int,               # small tails get merged, not dropped
    max_sentences_per_chunk: int = 80,
    device: Optional[str] = None,
) -> List[Dict]:
    """
    Heading + Semantic chunking (larger chunks, fewer splits)

    Changes vs old version:
    1) target_tokens is SOFT: we only flush at/after target_tokens if topic shifts.
    2) sim_threshold should be lower (e.g., 0.60) to reduce topic-shift splits.
    3) Small tail chunks (< min_tokens) are MERGED into previous chunk instead of dropped.
    """

    model = SentenceTransformer(embed_model_name, device=device) if device else SentenceTransformer(embed_model_name)

    lines = md.splitlines()

    # Build sections by heading stack
    sections: List[Tuple[List[Tuple[int, str]], List[str]]] = []
    heading_stack: List[Tuple[int, str]] = []
    buf: List[str] = []

    def flush_section():
        nonlocal buf
        if buf:
            sections.append((heading_stack.copy(), buf))
            buf = []

    for ln in lines:
        m = HEADING_RE.match(ln)
        if m:
            flush_section()
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            buf.append(ln)

    flush_section()

    chunks: List[Dict] = []

    for stack, sec_lines in sections:
        sec_text = "\n".join(sec_lines).strip()
        if not sec_text:
            continue

        heading_path = " > ".join([t for _, t in stack]) if stack else ""
        prefix = f"## {heading_path}\n\n" if heading_path else ""

        sentences = split_sentences(sec_text)
        if not sentences:
            continue

        # Embed sentences
        embs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)

        current_sents: List[str] = []
        current_emb: Optional[np.ndarray] = None
        current_tokens = tokenize_rough(prefix)

        def flush(force: bool = False):
            """
            - If chunk is too small and not forced: keep accumulating
            - If forced and still small: merge into previous chunk (if exists)
            """
            nonlocal current_sents, current_emb, current_tokens

            if not current_sents:
                return

            body = " ".join(current_sents).strip()
            text = (prefix + body).strip() if prefix else body
            tok = tokenize_rough(text)

            # Not enough yet -> keep collecting (unless forced)
            if tok < min_tokens and not force:
                return

            # Forced but still too small -> merge into previous if possible
            if tok < min_tokens and chunks:
                chunks[-1]["text"] = (chunks[-1]["text"].rstrip() + " " + body).strip()
                chunks[-1]["tokens_est"] = tokenize_rough(chunks[-1]["text"])
            else:
                chunks.append({"heading_path": heading_path, "text": text, "tokens_est": tok})

            current_sents = []
            current_emb = None
            current_tokens = tokenize_rough(prefix)

        for sent, emb in zip(sentences, embs):
            sent_tok = tokenize_rough(sent)

            if not current_sents:
                current_sents.append(sent)
                current_emb = emb
                current_tokens += sent_tok
                continue

            # similarity with current topic vector
            sim = cosine(current_emb, emb) if current_emb is not None else 1.0
            topic_shift = sim < sim_threshold

            too_long = (current_tokens + sent_tok) > max_tokens
            too_many = len(current_sents) >= max_sentences_per_chunk

            # Hard splits: max_tokens / max_sentences
            if (too_long or too_many) and current_sents:
                flush(force=True)

            # Add the sentence after potential hard flush
            if not current_sents:
                current_sents.append(sent)
                current_emb = emb
                current_tokens = tokenize_rough(prefix) + sent_tok
            else:
                current_sents.append(sent)
                current_tokens += sent_tok

                # update topic embedding (running mean)
                if current_emb is None:
                    current_emb = emb
                else:
                    current_emb = (current_emb * 0.7) + (emb * 0.3)
                    n = np.linalg.norm(current_emb) + 1e-9
                    current_emb = current_emb / n

            # SOFT target: only flush at/after target_tokens if topic has shifted
            if current_tokens >= target_tokens and topic_shift:
                flush(force=True)

            # Also, if topic shift happens and chunk already has decent size, flush
            if topic_shift and current_tokens >= min_tokens:
                flush(force=True)

        # Final flush: merge small tail chunk if needed
        flush(force=True)

    # Final guard (should already be okay)
    return [c for c in chunks if c["text"].strip() and c["tokens_est"] >= min_tokens]
