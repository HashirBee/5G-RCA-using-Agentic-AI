from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from RAG.config import RAGConfig
from RAG.env import load_project_env
from logger import get_logger

logger = get_logger(__name__)

SUPPORTED_DOCUMENT_SUFFIXES = {
    ".csv",
    ".json",
    ".log",
    ".md",
    ".pdf",
    ".rst",
    ".text",
    ".txt",
}


@dataclass(slots=True, frozen=True)
class RetrievedChunk:
    source_path: str
    chunk_id: str
    content: str
    distance: float | None = None


class PersistentKnowledgeIndex:
    def __init__(self, collection: Any, config: RAGConfig) -> None:
        self._collection = collection
        self._config = config

    def retrieve(self, query_text: str, top_k: int) -> list[RetrievedChunk]:
        query_embedding = _embed_texts(
            texts=[query_text],
            model_name=self._config.embedding_model,
            task_type="retrieval_query",
            api_key_env_vars=self._config.gemini_api_key_env_vars,
            project_root=self._config.project_root,
        )[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
            chunks.append(
                RetrievedChunk(
                    source_path=str(metadata.get("source_path", "")),
                    chunk_id=str(metadata.get("chunk_id", "")),
                    content=str(document),
                    distance=float(distance) if distance is not None else None,
                )
            )
        return chunks


def load_or_build_knowledge_index(config: RAGConfig) -> PersistentKnowledgeIndex:
    document_paths = _list_document_paths(Path(config.knowledge_base_dir))
    current_manifest = _build_manifest(
        document_paths=document_paths,
        knowledge_base_dir=Path(config.knowledge_base_dir),
        config=config,
    )
    config.index_dir.mkdir(parents=True, exist_ok=True)
    client = _create_persistent_client(config.index_dir)

    if _manifest_matches(config.manifest_path, current_manifest):
        collection = _get_existing_collection(client, config.collection_name)
        if collection is not None:
            logger.info("Loaded existing knowledge index from %s", config.index_dir)
            return PersistentKnowledgeIndex(collection=collection, config=config)

    logger.info("Building knowledge index from %s", config.knowledge_base_dir)
    collection = _rebuild_collection(client=client, config=config, document_paths=document_paths)
    config.manifest_path.write_text(json.dumps(current_manifest, indent=2), encoding="utf-8")
    logger.info("Knowledge index written to %s", config.index_dir)
    return PersistentKnowledgeIndex(collection=collection, config=config)


def _create_persistent_client(index_dir: Path):
    try:
        import chromadb
    except ImportError as exc:
        raise ImportError(
            "chromadb is required for the persistent knowledge index. "
            "Install project dependencies before running fiveg-rag-infer."
        ) from exc

    return chromadb.PersistentClient(path=str(index_dir))


def _get_existing_collection(client, collection_name: str):
    try:
        return client.get_collection(name=collection_name)
    except Exception:
        return None


def _rebuild_collection(client, config: RAGConfig, document_paths: list[Path]):
    try:
        client.delete_collection(name=config.collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=config.collection_name)
    documents, metadatas, ids = _build_chunk_payloads(document_paths=document_paths, config=config)
    embeddings = _embed_texts(
        texts=documents,
        model_name=config.embedding_model,
        task_type="retrieval_document",
        api_key_env_vars=config.gemini_api_key_env_vars,
        project_root=config.project_root,
    )
    batch_size = 32
    for start in range(0, len(documents), batch_size):
        stop = start + batch_size
        collection.add(
            ids=ids[start:stop],
            documents=documents[start:stop],
            metadatas=metadatas[start:stop],
            embeddings=embeddings[start:stop],
        )
    return collection


def _build_chunk_payloads(document_paths: list[Path], config: RAGConfig) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    for document_path in document_paths:
        raw_text = _read_document_text(document_path)
        chunks = _split_text(
            raw_text,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        relative_path = document_path.relative_to(config.knowledge_base_dir).as_posix()
        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"{relative_path}::chunk-{chunk_index}"
            documents.append(chunk)
            metadatas.append(
                {
                    "source_path": relative_path,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                }
            )
            ids.append(chunk_id)

    if not documents:
        raise ValueError(
            f"No chunkable knowledge-base content found in {config.knowledge_base_dir}. "
            "Add text or PDF documents before running RAG inference."
        )

    return documents, metadatas, ids


def _list_document_paths(knowledge_base_dir: Path) -> list[Path]:
    if not knowledge_base_dir.exists():
        raise FileNotFoundError(
            f"Knowledge-base documents directory not found: {knowledge_base_dir}"
        )
    if not knowledge_base_dir.is_dir():
        raise ValueError(
            f"Knowledge-base path must be a directory: {knowledge_base_dir}"
        )

    document_paths = sorted(
        path
        for path in knowledge_base_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOCUMENT_SUFFIXES
    )
    if not document_paths:
        suffixes = ", ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES))
        raise ValueError(
            f"No supported knowledge-base documents were found in {knowledge_base_dir}. "
            f"Supported suffixes: {suffixes}"
        )
    return document_paths


def _build_manifest(
    document_paths: list[Path],
    knowledge_base_dir: Path,
    config: RAGConfig,
) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in document_paths:
        sha256 = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                sha256.update(chunk)
        stat = path.stat()
        files.append(
            {
                "path": path.relative_to(knowledge_base_dir).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha256.hexdigest(),
            }
        )

    return {
        "embedding_model": config.embedding_model,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "files": files,
    }


def _manifest_matches(manifest_path: Path, current_manifest: dict[str, Any]) -> bool:
    if not manifest_path.exists():
        return False

    try:
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return saved_manifest == current_manifest


def _read_document_text(document_path: Path) -> str:
    suffix = document_path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "pypdf is required to index PDF knowledge-base documents. "
                "Install project dependencies before running fiveg-rag-infer."
            ) from exc

        reader = PdfReader(str(document_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages)
    else:
        text = document_path.read_text(encoding="utf-8", errors="ignore")

    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        raise ValueError(f"Knowledge-base document is empty: {document_path}")
    return normalized


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    def push_chunk(value: str) -> None:
        normalized = value.strip()
        if normalized:
            chunks.append(normalized)

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            push_chunk(current)
            current = ""

        if len(paragraph) <= chunk_size:
            current = paragraph
            continue

        start = 0
        step = chunk_size - chunk_overlap
        while start < len(paragraph):
            stop = min(len(paragraph), start + chunk_size)
            push_chunk(paragraph[start:stop])
            if stop >= len(paragraph):
                break
            start += step

    push_chunk(current)
    return chunks


def _embed_texts(
    texts: list[str],
    model_name: str,
    task_type: str,
    api_key_env_vars: tuple[str, ...],
    project_root: Path,
) -> list[list[float]]:
    if not texts:
        return []

    api_key = _resolve_api_key(api_key_env_vars, project_root)
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "google-genai is required for Gemini embeddings. "
            "Install project dependencies before running fiveg-rag-infer."
        ) from exc

    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=model_name,
        contents=texts,
    )
    embeddings = getattr(response, "embeddings", None)
    if not embeddings:
        raise ValueError("Gemini embedding API returned no embeddings.")
    return [list(float(value) for value in embedding.values) for embedding in embeddings]


def _resolve_api_key(api_key_env_vars: tuple[str, ...], project_root: Path) -> str:
    import os

    load_project_env(project_root)

    for env_var in api_key_env_vars:
        value = os.getenv(env_var)
        if value:
            return value

    expected = ", ".join(api_key_env_vars)
    raise EnvironmentError(
        f"Gemini API key not found. Set one of these environment variables: {expected}"
    )
