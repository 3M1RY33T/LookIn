"""
Chunking for ingestion.

Word-count chunking alone cannot guarantee a chunk fits the embedding model:
500 words tokenises to ~557 word-pieces, and all-MiniLM-L6-v2 accepts 256, so
54% of every chunk was silently dropped before it reached its own vector.

When a tokenizer is supplied, chunks are packed by real token count against the
model's limit, so no chunk is ever truncated and chunks stay as large as the
model can actually take. The word-count path remains the default for callers
that have no tokenizer.
"""


def chunk_text(text, chunk_size=500, overlap=50, tokenizer=None, max_tokens=None):
    """
    Split text into overlapping chunks.

    Args:
        text:       Source text.
        chunk_size: Words per chunk, used when no tokenizer is given.
        overlap:    Words (or tokens) shared between consecutive chunks.
        tokenizer:  Optional HuggingFace fast tokenizer. When supplied, chunks
                    are packed to max_tokens real tokens instead of words.
        max_tokens: Token budget per chunk. Required with tokenizer.

    Returns:
        List of chunk strings, sliced verbatim from the source text.
    """
    if tokenizer is not None and max_tokens:
        return _chunk_by_tokens(text, tokenizer, max_tokens, overlap)

    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)

    for i in range(0, len(words), step):
        chunk = words[i:i + chunk_size]
        if chunk:  # Only add non-empty chunks
            chunks.append(" ".join(chunk))

    return chunks


def _chunk_by_tokens(text, tokenizer, max_tokens, overlap):
    """
    Pack chunks to a real token budget.

    Uses the tokenizer's offset mapping to slice the *original* string, so chunk
    text stays verbatim rather than being round-tripped through decode().
    """
    if not text.strip():
        return []

    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        offsets = encoded["offset_mapping"]
    except Exception:
        # Slow tokenizer, or one without offset mapping — fall back to words.
        return chunk_text(text, chunk_size=max_tokens // 2, overlap=overlap)

    # Drop zero-width tokens, which carry no source span to slice.
    offsets = [(s, e) for s, e in offsets if e > s]
    if not offsets:
        return []

    step = max(1, max_tokens - overlap)
    chunks = []

    for start in range(0, len(offsets), step):
        window = offsets[start:start + max_tokens]
        if not window:
            continue
        chunk = _fit(text, window, tokenizer, max_tokens)
        if chunk:
            chunks.append(chunk)

    return chunks


def _fit(text, window, tokenizer, max_tokens):
    """
    Slice the window out of text, shrinking it until it really fits.

    Tokenisation is not compositional: re-tokenising a character slice can yield
    a different count than the span had in place, because a token at the cut can
    split differently once its neighbours are gone. Packing to the budget is
    therefore close but not exact, so the result is verified and trimmed.
    """
    while window:
        chunk = text[window[0][0]:window[-1][1]].strip()
        if not chunk:
            return ""
        try:
            length = len(tokenizer(chunk, add_special_tokens=False)["input_ids"])
        except Exception:
            return chunk
        if length <= max_tokens:
            return chunk
        # Drop whole tokens from the tail rather than guessing at characters.
        window = window[:-max(1, length - max_tokens)]
    return ""


class RustTokenizer:
    """
    The subset of a HuggingFace fast tokenizer that ``chunk_text`` calls,
    backed directly by the Rust ``tokenizers.Tokenizer``.

    Parallel ingest ships the tokenizer to worker processes. Unpickling the
    transformers wrapper imports torch in every worker (~1s and a few hundred MB
    each); the Rust tokenizer it wraps does not, and it is the same tokenizer,
    so chunk boundaries are identical. It pickles as its JSON definition.
    """

    def __init__(self, definition: str):
        from tokenizers import Tokenizer

        self._definition = definition
        self._tokenizer = Tokenizer.from_str(definition)
        # The HF wrapper disables these per call with truncation=False; the raw
        # tokenizer would otherwise apply the model's saved truncation.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    @classmethod
    def from_hf(cls, hf_tokenizer) -> "RustTokenizer":
        return cls(hf_tokenizer.backend_tokenizer.to_str())

    def __reduce__(self):
        return (RustTokenizer, (self._definition,))

    def __call__(self, text, add_special_tokens=False, **_ignored):
        encoding = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": encoding.ids, "offset_mapping": encoding.offsets}
