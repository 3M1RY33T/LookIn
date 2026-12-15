"""
The chunk text and metadata for one collection, stored once.

The vector index and the keyword index both need the chunk text, and each used
to persist its own copy: on a 10,399-chunk corpus that is 9.6MB of duplicated
text on disk, loaded twice into RAM at boot. They now share this store.

Sharing is by object, not just by file — ``load_shared`` returns the same
instance to every caller reading the same path in a process, so the text exists
once in memory as well as once on disk. The cache is keyed on the file's
identity and mtime, so a re-ingest is picked up rather than served stale.

The format holds no pickles. An index file is derived from a ZIM someone
downloaded, and ``pickle.load`` on such a file executes whatever it contains.

Format 3 (current) is read lazily. The file is memory-mapped and a chunk's text
is decoded only when something asks for it — a search touches five chunks, not
the corpus — so a loaded collection costs its offsets arrays in RAM rather than
every chunk as a Python string. Metadata is stored once per distinct record
(in practice once per article) plus a per-chunk record id, instead of one JSON
object per chunk. Format 3 also carries ``entry_path`` (the chunk's article
path inside its ZIM), which ``get_article`` needs.

Format 2 (an ``np.savez`` archive) is still read, eagerly, so collections built
before format 3 keep searching; they lack ``entry_path`` and must be re-ingested
for ``get_article``.
"""

import json
import mmap
import os
import struct
from collections.abc import Sequence
from typing import Dict, List, Optional, Tuple

import numpy as np

from api.durability import atomic_write

STORE_SUFFIX = ".chunks"
STORE_FORMAT_VERSION = 3

# Formats this reader understands. 2 is read eagerly, 3 lazily.
READABLE_FORMATS = (2, 3)

_MAGIC = b"TSCHUNK\x00"      # format 2: followed by an np.savez archive
_MAGIC_V3 = b"TSCHNK3\x00"   # format 3: followed by a JSON header and raw sections
_ALIGN = 8


class _LazyStrings(Sequence):
    """
    Strings stored back to back in a mapped buffer, decoded on access.

    Behaves as a read-only list: ``len``, indexing (including negative indices
    and slices), iteration, and ``==`` against a list.
    """

    def __init__(self, buffer, offsets: np.ndarray, base: int):
        self._buffer = buffer
        self._offsets = offsets
        self._base = base

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def _decode(self, i: int) -> str:
        start = self._base + int(self._offsets[i])
        end = self._base + int(self._offsets[i + 1])
        return bytes(self._buffer[start:end]).decode("utf-8")

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._decode(j) for j in range(*i.indices(len(self)))]
        n = len(self)
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("chunk index out of range")
        return self._decode(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._decode(i)

    def __eq__(self, other):
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented

    __hash__ = None


class _LazyMetadata(Sequence):
    """
    Per-chunk metadata: a record id per chunk, records decoded on access.

    Each access returns a fresh dict, so a caller mutating one cannot change
    what the next caller sees.
    """

    def __init__(self, records: _LazyStrings, record_ids: np.ndarray):
        self._records = records
        self._record_ids = record_ids

    def __len__(self) -> int:
        return len(self._record_ids)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        n = len(self)
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("chunk index out of range")
        return json.loads(self._records[int(self._record_ids[i])])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __eq__(self, other):
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented

    __hash__ = None


def _pack_strings(values: List[bytes]) -> Tuple[np.ndarray, bytes]:
    offsets = np.zeros(len(values) + 1, dtype=np.int64)
    if values:
        np.cumsum([len(v) for v in values], out=offsets[1:])
    return offsets, b"".join(values)


class ChunkStore:
    """Chunk text and per-chunk metadata for one collection."""

    def __init__(
        self,
        texts: Optional[Sequence] = None,
        metadata: Optional[Sequence] = None,
        format_version: int = STORE_FORMAT_VERSION,
    ):
        self.texts = texts if texts is not None else []
        self.metadata = metadata if metadata is not None else []
        # The on-disk format this store was read from (or will be written as).
        self.format_version = format_version

    @property
    def read_only(self) -> bool:
        return not isinstance(self.texts, list)

    def extend(self, chunks: List[str], metadata: Optional[List[dict]] = None) -> None:
        if self.read_only:
            raise TypeError(
                "This chunk store was loaded lazily from disk and is read-only. "
                "Build a new store to add chunks."
            )
        self.texts.extend(chunks)
        self.metadata.extend(metadata if metadata is not None else [{} for _ in chunks])

    def __len__(self) -> int:
        return len(self.texts)

    # ---- persistence ----------------------------------------------------

    def save(self, path: str) -> None:
        """Write the store atomically (format 3), so a reader never sees it half-written."""
        text_offsets, text_blob = _pack_strings([t.encode("utf-8") for t in self.texts])

        # One record per distinct metadata dict. Every chunk of an article has
        # the same metadata, so this stores it once per article.
        record_index: Dict[str, int] = {}
        records: List[bytes] = []
        record_ids = np.empty(len(self.metadata), dtype=np.int32)
        for i, meta in enumerate(self.metadata):
            key = json.dumps(meta or {}, ensure_ascii=False, sort_keys=True)
            rid = record_index.get(key)
            if rid is None:
                rid = record_index[key] = len(records)
                records.append(key.encode("utf-8"))
            record_ids[i] = rid
        record_offsets, record_blob = _pack_strings(records)

        sections = [
            ("text_offsets", text_offsets.tobytes()),
            ("record_ids", record_ids.tobytes()),
            ("record_offsets", record_offsets.tobytes()),
            ("text_blob", text_blob),
            ("record_blob", record_blob),
        ]

        # The header records where each section starts; its own length depends
        # on those numbers, so lay out against a fixed-width header.
        header_size = 4096
        layout = {}
        position = len(_MAGIC_V3) + 8 + header_size
        for name, data in sections:
            position += (-position) % _ALIGN
            layout[name] = [position, len(data)]
            position += len(data)
        header = json.dumps(
            {
                "version": STORE_FORMAT_VERSION,
                "count": len(self.texts),
                "records": len(records),
                "sections": layout,
            }
        ).encode("utf-8")
        if len(header) > header_size:
            raise ValueError("chunk store header overflow")

        with atomic_write(f"{path}{STORE_SUFFIX}", "wb") as handle:
            handle.write(_MAGIC_V3)
            handle.write(struct.pack("<Q", len(header)))
            handle.write(header.ljust(header_size, b" "))
            written = len(_MAGIC_V3) + 8 + header_size
            for name, data in sections:
                start = layout[name][0]
                handle.write(b"\x00" * (start - written))
                handle.write(data)
                written = start + len(data)

    @classmethod
    def read(cls, path: str) -> "ChunkStore":
        store_path = f"{path}{STORE_SUFFIX}"
        if not os.path.exists(store_path):
            raise FileNotFoundError(f"Chunk store not found: {store_path}")

        with open(store_path, "rb") as handle:
            magic = handle.read(len(_MAGIC))
            if magic == _MAGIC_V3:
                return cls._read_v3(store_path, handle)
            if magic != _MAGIC:
                raise ValueError(
                    f"'{store_path}' is not a LookIn chunk store, or predates "
                    f"format {min(READABLE_FORMATS)}. Re-ingest the collection."
                )
            return cls._read_v2(store_path, handle)

    @classmethod
    def _read_v2(cls, store_path: str, handle) -> "ChunkStore":
        # allow_pickle stays False: this file came from a downloaded ZIM.
        with np.load(handle, allow_pickle=False) as data:
            version = int(data["version"][0])
            if version != 2:
                raise ValueError(
                    f"Chunk store '{store_path}' has format {version}, "
                    f"expected one of {READABLE_FORMATS}. Re-ingest the collection."
                )
            offsets = data["offsets"]
            blob = data["blob"].tobytes()
            metadata = json.loads(data["metadata"].tobytes().decode("utf-8") or "[]")

        texts = [
            blob[offsets[i] : offsets[i + 1]].decode("utf-8")
            for i in range(len(offsets) - 1)
        ]
        return cls(texts, metadata, format_version=2)

    @classmethod
    def _read_v3(cls, store_path: str, handle) -> "ChunkStore":
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
        if header.get("version") != 3:
            raise ValueError(
                f"Chunk store '{store_path}' has format {header.get('version')}, "
                f"expected one of {READABLE_FORMATS}. Re-ingest the collection."
            )
        count = int(header["count"])
        records = int(header["records"])
        sections = header["sections"]

        if os.path.getsize(store_path) == 0:
            raise ValueError(f"'{store_path}' is empty")
        # The mapping outlives the file handle; it stays valid if the file is
        # later replaced, because an atomic replace makes a new inode.
        buffer = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)

        def array(name, dtype, length):
            start, size = sections[name]
            arr = np.frombuffer(buffer, dtype=dtype, count=length, offset=start)
            if arr.nbytes != size:
                raise ValueError(f"'{store_path}' is truncated ({name})")
            return arr

        text_offsets = array("text_offsets", np.int64, count + 1)
        record_ids = array("record_ids", np.int32, count)
        record_offsets = array("record_offsets", np.int64, records + 1)

        texts = _LazyStrings(buffer, text_offsets, sections["text_blob"][0])
        record_strings = _LazyStrings(buffer, record_offsets, sections["record_blob"][0])
        return cls(texts, _LazyMetadata(record_strings, record_ids), format_version=3)


def store_exists(path: str) -> bool:
    return os.path.exists(f"{path}{STORE_SUFFIX}")


_cache: Dict[str, Tuple[tuple, ChunkStore]] = {}


def _stamp(store_path: str) -> tuple:
    stat = os.stat(store_path)
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


def load_shared(path: str) -> ChunkStore:
    """
    Load a chunk store, returning the same object to every caller in this
    process so the vector and keyword indexes share one copy in memory.
    """
    store_path = f"{path}{STORE_SUFFIX}"
    if not os.path.exists(store_path):
        raise FileNotFoundError(f"Chunk store not found: {store_path}")

    key = os.path.abspath(store_path)
    stamp = _stamp(store_path)
    cached = _cache.get(key)
    if cached and cached[0] == stamp:
        return cached[1]

    store = ChunkStore.read(path)
    _cache[key] = (stamp, store)
    return store


def clear_cache() -> None:
    """Forget every shared store. For tests, and after deleting indexes."""
    _cache.clear()
