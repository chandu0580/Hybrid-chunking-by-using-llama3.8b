import re
import math
from collections import Counter

PAGE_NUM_PATTERNS = [
    r"^\s*\d+\s*$",
    r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$",
    r"^\s*p\.\s*\d+\s*$",
]

def normalize_text(md: str) -> str:
    md = md.replace("\r\n", "\n").replace("\r", "\n")
    md = re.sub(r"[ \t]+", " ", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()

def dehyphenate_linebreaks(md: str) -> str:
    return re.sub(r"(\w)-\n(\w)", r"\1\2", md)

def remove_page_number_lines(md: str) -> str:
    out = []
    for line in md.splitlines():
        s = line.strip()
        if not s:
            out.append(line)
            continue
        if any(re.match(p, s, flags=re.IGNORECASE) for p in PAGE_NUM_PATTERNS):
            continue
        out.append(line)
    return "\n".join(out)

def remove_toc_blocks(md: str) -> str:
    lines = md.splitlines()
    cleaned = []
    i = 0

    def is_toc_line(s: str) -> bool:
        s = s.strip()
        if not s:
            return False
        if re.search(r"\.{3,}\s*\d+\s*$", s):
            return True
        if re.match(r"^[A-Za-z0-9][A-Za-z0-9 \-,:()]{3,80}\s+\d+\s*$", s):
            if "shall" in s.lower() or "must" in s.lower():
                return False
            return True
        return False

    while i < len(lines):
        s = lines[i].strip()

        if re.match(r"^(table of contents|contents)\s*$", s, flags=re.IGNORECASE):
            # Skip following TOC-like lines
            cleaned.append(lines[i])  # keep heading (optional)
            i += 1
            toc_run = 0
            while i < len(lines) and toc_run < 900:
                if is_toc_line(lines[i]) or not lines[i].strip():
                    i += 1
                    toc_run += 1
                    continue
                if re.match(r"^#{1,6}\s+\S", lines[i]):
                    break
                break
            continue

        if is_toc_line(lines[i]):
            j = i
            run = 0
            while j < len(lines) and is_toc_line(lines[j]):
                run += 1
                j += 1
            if run >= 8:
                i = j
                continue

        cleaned.append(lines[i])
        i += 1

    return "\n".join(cleaned)

def remove_repeated_boilerplate_lines(md: str, min_len: int = 12, frac: float = 0.30) -> str:
    """
    Removes high-frequency repeated lines (header/footer banners, watermarks etc).
    """
    lines = [ln.strip() for ln in md.splitlines()]
    candidates = [ln for ln in lines if len(ln) >= min_len and not re.match(r"^#{1,6}\s+", ln)]
    counts = Counter(candidates)
    total = max(1, len(candidates))
    threshold = max(3, int(math.ceil(frac * total)))
    repeated = {ln for ln, c in counts.items() if c >= threshold}

    out = []
    for raw in md.splitlines():
        if raw.strip() in repeated:
            continue
        out.append(raw)
    return "\n".join(out)

def final_cleanup(md: str) -> str:
    md = normalize_text(md)
    md = dehyphenate_linebreaks(md)
    md = remove_page_number_lines(md)
    md = remove_toc_blocks(md)
    md = remove_repeated_boilerplate_lines(md, min_len=12, frac=0.30)
    md = normalize_text(md)
    return md
