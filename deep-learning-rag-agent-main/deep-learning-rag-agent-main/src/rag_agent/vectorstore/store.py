"""
store.py
========
ChromaDB vector store management.

Handles all interactions with the persistent ChromaDB collection:
initialisation, ingestion, duplicate detection, and retrieval.

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from loguru import logger

from rag_agent.agent.state import (
    ChunkMetadata,
    DocumentChunk,
    IngestionResult,
    RetrievedChunk,
)
from rag_agent.config import EmbeddingFactory, Settings, get_settings

# Project root resolved absolutely so CHROMA_DB_PATH=./data/chroma_db
# works regardless of which directory the app is launched from.
# store.py → vectorstore → rag_agent → src → project root
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class VectorStoreManager:
    """
    Manages the ChromaDB persistent vector store for the corpus.

    All corpus ingestion and retrieval operations pass through this class.
    It is the single point of contact between the application and ChromaDB.

    Parameters
    ----------
    settings : Settings, optional
        Application settings. Uses get_settings() singleton if not provided.

    Example
    -------
    >>> manager = VectorStoreManager()
    >>> result = manager.ingest(chunks)
    >>> print(f"Ingested: {result.ingested}, Skipped: {result.skipped}")
    >>>
    >>> chunks = manager.query("explain the vanishing gradient problem", k=4)
    >>> for chunk in chunks:
    ...     print(chunk.to_citation(), chunk.score)
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embeddings = EmbeddingFactory(self._settings).create()
        self._client = None
        self._collection = None
        self._initialise()

    # -----------------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------------

    def _initialise(self) -> None:
        """
        Create or connect to the persistent ChromaDB client and collection.

        Creates the chroma_db_path directory if it does not exist.
        Uses PersistentClient so data survives between application restarts.

        Called automatically during __init__. Should not be called directly.

        Raises
        ------
        RuntimeError
            If ChromaDB cannot be initialised at the configured path.
        """
        try:
            # Resolve relative paths (e.g. ./data/chroma_db) against the
            # project root so the path is always absolute and correct
            # regardless of which directory the app is launched from.
            raw_path = Path(self._settings.chroma_db_path)
            db_path = (
                raw_path if raw_path.is_absolute()
                else (_PROJECT_ROOT / raw_path).resolve()
            )
            db_path.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(path=str(db_path))

            self._collection = self._client.get_or_create_collection(
                name=self._settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )

            logger.info(
                f"ChromaDB initialised at '{db_path}' — "
                f"collection '{self._settings.chroma_collection_name}' "
                f"has {self._collection.count()} chunks."
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialise ChromaDB at '{self._settings.chroma_db_path}': {exc}"
            ) from exc

    # -----------------------------------------------------------------------
    # Duplicate Detection
    # -----------------------------------------------------------------------

    @staticmethod
    def generate_chunk_id(source: str, chunk_text: str) -> str:
        """
        Generate a deterministic chunk ID from source filename and content.

        Using a content hash ensures two uploads of the same file produce
        the same IDs, making duplicate detection reliable regardless of
        filename changes.

        Parameters
        ----------
        source : str
            The source filename (e.g. 'lstm.md').
        chunk_text : str
            The full text content of the chunk.

        Returns
        -------
        str
            A 16-character hex string derived from SHA-256 of the inputs.
        """
        content = f"{source}::{chunk_text}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def check_duplicate(self, chunk_id: str) -> bool:
        """
        Check whether a chunk with this ID already exists in the collection.

        Parameters
        ----------
        chunk_id : str
            The deterministic chunk ID to check.

        Returns
        -------
        bool
            True if the chunk already exists (duplicate). False otherwise.

        Interview talking point: content-addressed deduplication is more
        robust than filename-based deduplication because it detects identical
        content even when files are renamed or re-uploaded.
        """
        result = self._collection.get(ids=[chunk_id])
        return len(result["ids"]) > 0

    # -----------------------------------------------------------------------
    # Ingestion
    # -----------------------------------------------------------------------

    def ingest(self, chunks: list[DocumentChunk]) -> IngestionResult:
        """
        Embed and store a list of DocumentChunks in ChromaDB.

        Checks each chunk for duplicates before embedding. Skips duplicates
        silently and records the count in the returned IngestionResult.

        Parameters
        ----------
        chunks : list[DocumentChunk]
            Prepared chunks with text and metadata. Use DocumentChunker
            to produce these from raw files.

        Returns
        -------
        IngestionResult
            Summary with counts of ingested, skipped, and errored chunks.

        Notes
        -----
        Embeds in batches of 100 to avoid memory issues with large corpora.
        Uses upsert (not add) so re-ingestion of modified content updates
        existing chunks rather than raising an error.

        Interview talking point: batch processing with a configurable
        batch size is a production pattern that prevents OOM errors when
        ingesting large document sets.
        """
        result = IngestionResult()
        batch_size = 100

        # Separate new chunks from duplicates
        new_chunks: list[DocumentChunk] = []
        for chunk in chunks:
            if self.check_duplicate(chunk.chunk_id):
                result.skipped += 1
                logger.debug(f"Skipping duplicate chunk: {chunk.chunk_id}")
            else:
                new_chunks.append(chunk)

        # Embed and upsert in batches
        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]
            try:
                texts = [c.chunk_text for c in batch]
                embeddings = self._embeddings.embed_documents(texts)

                self._collection.upsert(
                    ids=[c.chunk_id for c in batch],
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=[c.metadata.to_dict() for c in batch],
                )
                result.ingested += len(batch)
                result.document_ids.extend(
                    list({c.metadata.source for c in batch})
                )
            except Exception as exc:
                error_msg = f"Batch {i // batch_size} failed: {exc}"
                logger.error(error_msg)
                result.errors.append(error_msg)

        logger.info(
            f"Ingestion complete — ingested: {result.ingested}, "
            f"skipped: {result.skipped}, errors: {len(result.errors)}"
        )
        return result

    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        k: int | None = None,
        topic_filter: str | None = None,
        difficulty_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Applies similarity threshold filtering — chunks below
        settings.similarity_threshold are excluded from results.

        Parameters
        ----------
        query_text : str
            The user query or rewritten query to retrieve against.
        k : int, optional
            Number of chunks to retrieve. Defaults to settings.retrieval_k.
        topic_filter : str, optional
            Restrict retrieval to a specific topic (e.g. 'LSTM').
        difficulty_filter : str, optional
            Restrict retrieval to a difficulty level.

        Returns
        -------
        list[RetrievedChunk]
            Chunks sorted by similarity score descending.
            Empty list if no chunks meet the similarity threshold.
        """
        k = k or self._settings.retrieval_k

        # Build optional metadata where-filter
        where_filter: dict | None = None
        if topic_filter and difficulty_filter:
            where_filter = {
                "$and": [
                    {"topic": {"$eq": topic_filter}},
                    {"difficulty": {"$eq": difficulty_filter}},
                ]
            }
        elif topic_filter:
            where_filter = {"topic": {"$eq": topic_filter}}
        elif difficulty_filter:
            where_filter = {"difficulty": {"$eq": difficulty_filter}}

        # Embed the query
        query_embedding = self._embeddings.embed_query(query_text)

        # Query ChromaDB — clamp k to collection size to avoid exceptions
        effective_k = min(k, self._collection.count())
        if effective_k == 0:
            return []

        query_kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": effective_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        raw = self._collection.query(**query_kwargs)

        # Convert distances → similarity scores and apply threshold
        retrieved: list[RetrievedChunk] = []
        ids = raw["ids"][0]
        documents = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            # ChromaDB cosine distance is in [0, 2]; convert to similarity in [0, 1]
            score = 1.0 - (distance / 2.0)
            if score < self._settings.similarity_threshold:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    chunk_text=text,
                    metadata=ChunkMetadata.from_dict(meta),
                    score=score,
                )
            )

        # Sort highest score first
        retrieved.sort(key=lambda c: c.score, reverse=True)
        logger.debug(f"Query returned {len(retrieved)} chunks above threshold.")
        return retrieved

    # -----------------------------------------------------------------------
    # Corpus Inspection
    # -----------------------------------------------------------------------

    def list_documents(self) -> list[dict]:
        """
        Return a list of all unique source documents in the collection.

        Used by the UI to populate the document viewer panel.

        Returns
        -------
        list[dict]
            Each item contains: source (str), topic (str), chunk_count (int).
        """
        if self._collection.count() == 0:
            return []

        all_meta = self._collection.get(include=["metadatas"])["metadatas"]

        docs: dict[str, dict] = {}
        for meta in all_meta:
            source = meta.get("source", "unknown")
            if source not in docs:
                docs[source] = {
                    "source": source,
                    "topic": meta.get("topic", "unknown"),
                    "chunk_count": 0,
                }
            docs[source]["chunk_count"] += 1

        return sorted(docs.values(), key=lambda d: d["source"])

    def get_document_chunks(self, source: str) -> list[DocumentChunk]:
        """
        Retrieve all chunks belonging to a specific source document.

        Parameters
        ----------
        source : str
            The source filename to retrieve chunks for.

        Returns
        -------
        list[DocumentChunk]
            All chunks from this source.
        """
        raw = self._collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )

        chunks = []
        for chunk_id, text, meta in zip(
            raw["ids"], raw["documents"], raw["metadatas"]
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    chunk_text=text,
                    metadata=ChunkMetadata.from_dict(meta),
                )
            )
        return chunks

    def get_collection_stats(self) -> dict:
        """
        Return summary statistics about the current collection.

        Returns
        -------
        dict
            Keys: total_chunks, topics (list), sources (list),
            bonus_topics_present (bool).
        """
        if self._collection.count() == 0:
            return {
                "total_chunks": 0,
                "topics": [],
                "sources": [],
                "bonus_topics_present": False,
            }

        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        topics = sorted({m.get("topic", "") for m in all_meta if m.get("topic")})
        sources = sorted({m.get("source", "") for m in all_meta if m.get("source")})
        bonus = any(m.get("is_bonus", "false") == "true" for m in all_meta)

        return {
            "total_chunks": self._collection.count(),
            "topics": topics,
            "sources": sources,
            "bonus_topics_present": bonus,
        }

    def delete_document(self, source: str) -> int:
        """
        Remove all chunks from a specific source document.

        Parameters
        ----------
        source : str
            Source filename to remove.

        Returns
        -------
        int
            Number of chunks deleted.
        """
        existing = self._collection.get(
            where={"source": source}, include=[]
        )
        count = len(existing["ids"])
        if count > 0:
            self._collection.delete(where={"source": source})
            logger.info(f"Deleted {count} chunks for source '{source}'.")
        return count
