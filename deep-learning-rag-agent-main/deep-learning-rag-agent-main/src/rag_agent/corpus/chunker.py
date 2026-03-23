"""
chunker.py
==========
Document loading and chunking pipeline.

Handles ingestion of raw files (PDF and Markdown) into structured
DocumentChunk objects ready for embedding and vector store storage.

Per-chunk metadata can be embedded directly in Markdown files using
a YAML front-matter block at the top of each ## section:

    ## Section Title
    <!-- meta
    type: architecture
    difficulty: advanced
    related_topics: ["CNN", "backpropagation"]
    -->
    Content of the chunk...

If no per-chunk meta block is present, metadata is inferred from
the filename convention: <topic>_<difficulty>[_type].md

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

import re
import json
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from loguru import logger

from rag_agent.agent.state import ChunkMetadata, DocumentChunk
from rag_agent.config import Settings, get_settings
from rag_agent.vectorstore.store import VectorStoreManager

# Topics flagged as bonus content
BONUS_TOPICS = {"som", "boltzmannmachine", "boltzmann", "gan"}

# Known valid topic names (used for filename inference)
VALID_TOPICS = {
    "ann", "cnn", "rnn", "lstm", "seq2seq",
    "autoencoder", "som", "boltzmannmachine", "gan",
}

# Markdown headers to split on (header marker, metadata key)
MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

# Regex to match an HTML comment meta block: <!-- meta ... -->
_META_BLOCK_RE = re.compile(
    r"<!--\s*meta\s*\n(.*?)\n\s*-->",
    re.DOTALL,
)

# Regex to parse simple key: value lines inside the meta block
_META_LINE_RE = re.compile(r"^\s*(\w+)\s*:\s*(.+)$")


class DocumentChunker:
    """
    Loads raw documents and splits them into DocumentChunk objects.

    Supports PDF and Markdown file formats. Chunking strategy uses
    recursive character splitting with configurable chunk size and
    overlap.

    Per-chunk metadata is parsed from HTML comment blocks embedded
    in each Markdown section. Fields not specified in the block
    inherit from the file-level metadata inferred from the filename.

    Parameters
    ----------
    settings : Settings, optional
        Application settings.

    Example
    -------
    >>> chunker = DocumentChunker()
    >>> chunks = chunker.chunk_file(
    ...     Path("data/corpus/lstm_intermediate.md"),
    ... )
    >>> print(f"Produced {len(chunks)} chunks")
    """

    DEFAULT_CHUNK_SIZE = 512
    DEFAULT_CHUNK_OVERLAP = 50

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    # -----------------------------------------------------------------------
    # Public Interface
    # -----------------------------------------------------------------------

    def chunk_file(
        self,
        file_path: Path,
        metadata_overrides: dict | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[DocumentChunk]:
        """
        Load a file and split it into DocumentChunks.

        For Markdown files, per-chunk metadata is read from embedded
        HTML comment blocks (<!-- meta ... -->). Fields not present
        in the block fall back to file-level inferred metadata.

        Parameters
        ----------
        file_path : Path
        metadata_overrides : dict, optional
        chunk_size : int
        chunk_overlap : int

        Returns
        -------
        list[DocumentChunk]
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            raw_chunks = self._chunk_pdf(file_path, chunk_size, chunk_overlap)
        elif suffix in {".md", ".markdown"}:
            raw_chunks = self._chunk_markdown(file_path, chunk_size, chunk_overlap)
        else:
            raise ValueError(
                f"Unsupported file type '{suffix}'. Supported formats: .pdf, .md"
            )

        # File-level base metadata (inferred from filename + caller overrides)
        base_metadata = self._infer_metadata(file_path, metadata_overrides)

        chunks: list[DocumentChunk] = []
        for raw in raw_chunks:
            text = raw.get("text", "").strip()
            if not text:
                continue

            # Parse per-chunk meta block then strip it from the text
            chunk_meta_overrides = self._extract_chunk_meta(text)
            clean_text = self._strip_meta_block(text)

            if not clean_text:
                continue

            # Merge: base → per-chunk overrides → caller overrides
            merged = self._merge_metadata(
                base_metadata, chunk_meta_overrides, metadata_overrides
            )

            chunk_id = VectorStoreManager.generate_chunk_id(
                file_path.name, clean_text
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    chunk_text=clean_text,
                    metadata=merged,
                )
            )

        logger.info(
            f"Chunked '{file_path.name}' -> {len(chunks)} chunks "
            f"(topic={base_metadata.topic}, difficulty={base_metadata.difficulty})"
        )
        return chunks

    def chunk_files(
        self,
        file_paths: list[Path],
        metadata_overrides: dict | None = None,
    ) -> list[DocumentChunk]:
        """
        Chunk multiple files in a single call.

        Per-file errors are logged and skipped so a single bad file
        does not block the rest of the batch.
        """
        all_chunks: list[DocumentChunk] = []
        for file_path in file_paths:
            try:
                chunks = self.chunk_file(
                    file_path, metadata_overrides=metadata_overrides
                )
                all_chunks.extend(chunks)
            except Exception as exc:
                logger.error(f"Failed to chunk '{file_path}': {exc}")
        return all_chunks

    # -----------------------------------------------------------------------
    # Per-Chunk Metadata Parsing
    # -----------------------------------------------------------------------

    @staticmethod
    def _extract_chunk_meta(text: str) -> dict:
        """
        Parse a <!-- meta ... --> block from a chunk's text.

        Supports these fields:
            type: architecture
            difficulty: advanced
            related_topics: ["LSTM", "vanishing_gradient"]

        Returns an empty dict if no meta block is present.
        """
        match = _META_BLOCK_RE.search(text)
        if not match:
            return {}

        overrides: dict = {}
        for line in match.group(1).splitlines():
            m = _META_LINE_RE.match(line)
            if not m:
                continue
            key, value = m.group(1).strip(), m.group(2).strip()

            if key == "related_topics":
                try:
                    overrides[key] = json.loads(value)
                except json.JSONDecodeError:
                    overrides[key] = [v.strip() for v in value.split(",") if v.strip()]
            elif key in {"type", "difficulty", "topic"}:
                overrides[key] = value
            elif key == "is_bonus":
                overrides[key] = value.lower() in {"true", "1", "yes"}

        return overrides

    @staticmethod
    def _strip_meta_block(text: str) -> str:
        """Remove the <!-- meta ... --> block from chunk text."""
        return _META_BLOCK_RE.sub("", text).strip()

    def _merge_metadata(
        self,
        base: ChunkMetadata,
        chunk_overrides: dict,
        caller_overrides: dict | None,
    ) -> ChunkMetadata:
        """
        Merge metadata in priority order:
            base (filename) < chunk_overrides (embedded meta block) < caller_overrides
        """
        merged = {
            "topic": base.topic,
            "difficulty": base.difficulty,
            "type": base.type,
            "source": base.source,
            "related_topics": list(base.related_topics),
            "is_bonus": base.is_bonus,
        }

        for key, value in chunk_overrides.items():
            if key in merged:
                merged[key] = value

        if caller_overrides:
            for key, value in caller_overrides.items():
                if key in merged:
                    merged[key] = value

        return ChunkMetadata(
            topic=merged["topic"],
            difficulty=merged["difficulty"],
            type=merged["type"],
            source=merged["source"],
            related_topics=merged["related_topics"],
            is_bonus=merged["is_bonus"],
        )

    # -----------------------------------------------------------------------
    # Format-Specific Loaders
    # -----------------------------------------------------------------------

    def _chunk_pdf(
        self,
        file_path: Path,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[dict]:
        """Load and chunk a PDF using PyPDFLoader + RecursiveCharacterTextSplitter."""
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        raw_chunks = []
        for page in pages:
            for text in splitter.split_text(page.page_content):
                cleaned = self._clean_pdf_text(text)
                if cleaned:
                    raw_chunks.append({
                        "text": cleaned,
                        "page": page.metadata.get("page", 0),
                    })

        return raw_chunks

    def _chunk_markdown(
        self,
        file_path: Path,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[dict]:
        """
        Load and chunk a Markdown file using MarkdownHeaderTextSplitter
        followed by RecursiveCharacterTextSplitter for oversized sections.
        """
        text = file_path.read_text(encoding="utf-8")

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=MARKDOWN_HEADERS,
            strip_headers=False,
        )
        header_splits = header_splitter.split_text(text)

        char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        raw_chunks = []
        for doc in header_splits:
            content = doc.page_content.strip()
            if not content:
                continue

            if len(content) <= chunk_size:
                raw_chunks.append({"text": content, "header": doc.metadata})
            else:
                for sub in char_splitter.split_text(content):
                    sub = sub.strip()
                    if sub:
                        raw_chunks.append({"text": sub, "header": doc.metadata})

        return raw_chunks

    # -----------------------------------------------------------------------
    # Metadata Inference
    # -----------------------------------------------------------------------

    def _infer_metadata(
        self,
        file_path: Path,
        overrides: dict | None = None,
    ) -> ChunkMetadata:
        """Infer ChunkMetadata from filename convention and apply overrides."""
        stem = file_path.stem.lower()
        parts = stem.split("_")

        topic = "unknown"
        difficulty = "intermediate"
        chunk_type = "concept_explanation"

        if parts:
            raw_topic = parts[0]
            if raw_topic in VALID_TOPICS:
                topic_map = {
                    "ann": "ANN", "cnn": "CNN", "rnn": "RNN",
                    "lstm": "LSTM", "seq2seq": "Seq2Seq",
                    "autoencoder": "Autoencoder", "som": "SOM",
                    "boltzmannmachine": "BoltzmannMachine", "gan": "GAN",
                }
                topic = topic_map.get(raw_topic, raw_topic.upper())

        if len(parts) >= 2 and parts[1] in {"beginner", "intermediate", "advanced"}:
            difficulty = parts[1]

        valid_types = {
            "concept_explanation", "architecture", "training_process",
            "use_case", "comparison", "mathematical_foundation",
        }
        if len(parts) >= 3 and parts[2] in valid_types:
            chunk_type = parts[2]

        is_bonus = topic.lower() in BONUS_TOPICS

        base: dict = {
            "topic": topic,
            "difficulty": difficulty,
            "type": chunk_type,
            "source": file_path.name,
            "related_topics": [],
            "is_bonus": is_bonus,
        }

        if overrides:
            for key, value in overrides.items():
                if key in base:
                    base[key] = value

        return ChunkMetadata(
            topic=base["topic"],
            difficulty=base["difficulty"],
            type=base["type"],
            source=base["source"],
            related_topics=base["related_topics"],
            is_bonus=base["is_bonus"],
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _clean_pdf_text(text: str) -> str:
        """Strip common PDF extraction noise."""
        text = text.strip()
        if len(text) < 40:
            return ""
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = [ln for ln in text.splitlines() if not ln.strip().isdigit()]
        return "\n".join(lines).strip()
