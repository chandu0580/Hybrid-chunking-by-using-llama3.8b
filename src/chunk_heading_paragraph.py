import re
from typing import List, Dict, Tuple

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)\s*$")

def tokenize_rough(s: str) -> int:
    return max(1, len(s) // 4)

def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

def is_listish(par: str) -> bool:
    lines = par.splitlines()
    if len(lines) < 2:
        return False
    list_like = 0
    for ln in lines[:12]:
        if re.match(r"^\s*([-*•]|\d+[\).])\s+\S", ln.strip()):
            list_like += 1
    return list_like >= 2

def chunk_heading_paragraph(md: str, target_tokens: int, max_tokens: int, min_tokens: int) -> List[Dict]:
    """
    Build sections by headings; within each section bundle paragraphs to target/max tokens.
    Keeps lists together. No page numbers added.
    """
    lines = md.splitlines()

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

        paragraphs = split_paragraphs(sec_text)

        current: List[str] = []
        current_tokens = tokenize_rough(prefix)

        def flush_current():
            nonlocal current, current_tokens
            if not current:
                return
            body = "\n\n".join(current).strip()
            text = (prefix + body).strip() if prefix else body
            tok = tokenize_rough(text)
            if tok >= min_tokens:
                chunks.append({"heading_path": heading_path, "text": text, "tokens_est": tok})
            current = []
            current_tokens = tokenize_rough(prefix)

        i = 0
        while i < len(paragraphs):
            p = paragraphs[i]
            p_tok = tokenize_rough(p)

            # Merge consecutive list-like paragraphs
            if is_listish(p):
                j = i + 1
                list_block = [p]
                while j < len(paragraphs) and is_listish(paragraphs[j]):
                    list_block.append(paragraphs[j])
                    j += 1
                p = "\n\n".join(list_block)
                p_tok = tokenize_rough(p)
                i = j
            else:
                i += 1

            # Too big paragraph => split sentences
            if p_tok > max_tokens:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
                for sent in sentences:
                    s_tok = tokenize_rough(sent)
                    if current_tokens + s_tok > max_tokens and current:
                        flush_current()
                    current.append(sent)
                    current_tokens += s_tok
                continue

            if current_tokens + p_tok > max_tokens and current:
                flush_current()

            current.append(p)
            current_tokens += p_tok

            if current_tokens >= target_tokens:
                flush_current()

        flush_current()

    return [c for c in chunks if c["text"].strip() and c["tokens_est"] >= min_tokens]
