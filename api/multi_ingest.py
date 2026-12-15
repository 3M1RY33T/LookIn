from typing import List

from tqdm import tqdm

from api.bm25_index import BM25Index
from api.embedder import Embedder
from api.durability import BuildLock
from api.ingest import iter_chunks
from api.vectordb import VectorDB, save_collection

# Chunks accumulated before each encode call. Larger batches let the encoder
# group similar lengths together, which costs less padding.
EMBED_BATCH_CHUNKS = 512


def _run_multi_ingest(zim_paths: List[str], output_name="combined_db"):
    """
    Ingest multiple ZIM files into a single vector database.

    Args:
        zim_paths: List of paths to ZIM files
        output_name: Name of the output database

    Returns:
        Dictionary with ingestion status
    """
    # Bulk embedding: PyTorch batches long chunks 2.5x faster than ONNX.
    embedder = Embedder.for_ingest()
    db = None
    total_articles = 0
    total_chunks = 0

    batch_chunks = []
    batch_metadata = []

    # Process each ZIM file
    for zim_path in zim_paths:
        print(f"\nProcessing: {zim_path}")
        try:
            for articles, chunks, metadata in tqdm(
                iter_chunks(zim_path, embedder), desc=zim_path
            ):
                batch_chunks.extend(chunks)
                batch_metadata.extend(metadata)
                total_articles += articles
                total_chunks += len(chunks)

                # Process batch when threshold reached
                if len(batch_chunks) >= EMBED_BATCH_CHUNKS:
                    embeddings = embedder.encode(batch_chunks)

                    if db is None:
                        db = VectorDB(dim=len(embeddings[0]))

                    db.add(embeddings, batch_chunks, batch_metadata)

                    batch_chunks = []
                    batch_metadata = []

        except Exception as e:
            print(f"Error processing {zim_path}: {str(e)}")
            continue

    # Process remaining batch
    if batch_chunks:
        embeddings = embedder.encode(batch_chunks)
        if db is None:
            db = VectorDB(dim=len(embeddings[0]))
        db.add(embeddings, batch_chunks, batch_metadata)

    if db is None:
        raise ValueError("No valid content found in any ZIM files")

    # Build the keyword index before anything is written, so the collection
    # lands as one consistent set of files.
    bm25 = BM25Index()
    bm25.build(db.texts)
    save_collection(output_name, db, bm25)

    return {
        "status": "completed",
        "output": output_name,
        "files_processed": len(zim_paths),
        "total_articles": total_articles,
        "total_chunks": total_chunks,
    }


def run_multi_ingest(zim_paths: List[str], output_name="combined_db"):
    """
    Build a collection, refusing to interleave with another build of the same
    one. Two concurrent ingests would leave a vector index and a keyword index
    that disagree about what a given chunk is.
    """
    with BuildLock(output_name, purpose="ingest"):
        return _run_multi_ingest(zim_paths, output_name)
