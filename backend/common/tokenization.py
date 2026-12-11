from __future__ import annotations

from functools import lru_cache

import tiktoken

from common.config import CHUNK_ENCODING


@lru_cache(maxsize=1)
def _get_encoding():
    try:
        return tiktoken.get_encoding(CHUNK_ENCODING)
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    encoding = _get_encoding()
    if encoding is None:
        return max(1, (len(text) + 3) // 4)
    try:
        return len(encoding.encode(text))
    except Exception:
        return max(1, (len(text) + 3) // 4)
