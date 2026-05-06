from __future__ import annotations

from pathlib import Path

from RAG.config import RAGConfig
from RAG.indexing import load_or_build_knowledge_index


class FakeCollection:
    def __init__(self) -> None:
        self.add_batches: list[dict[str, list[object]]] = []

    def add(self, *, ids, documents, metadatas, embeddings) -> None:
        self.add_batches.append(
            {
                "ids": list(ids),
                "documents": list(documents),
                "metadatas": list(metadatas),
                "embeddings": list(embeddings),
            }
        )

    def query(self, **kwargs):
        return {
            "documents": [["retrieved context"]],
            "metadatas": [[{"source_path": "guide.txt", "chunk_id": "guide::chunk-0"}]],
            "distances": [[0.1]],
        }


class FakeClient:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def get_collection(self, name: str):
        if name not in self.collections:
            raise KeyError(name)
        return self.collections[name]

    def get_or_create_collection(self, name: str):
        collection = self.collections.get(name)
        if collection is None:
            collection = FakeCollection()
            self.collections[name] = collection
        return collection

    def delete_collection(self, name: str) -> None:
        self.collections.pop(name, None)


def test_load_or_build_knowledge_index_reuses_existing_manifest(monkeypatch, tmp_path) -> None:
    documents_dir = tmp_path / "data" / "knowledge_base" / "documents"
    documents_dir.mkdir(parents=True)
    (documents_dir / "guide.txt").write_text(
        "5G congestion troubleshooting guidance.\n\nCheck tunnel utilization and queue depth.",
        encoding="utf-8",
    )

    client = FakeClient()
    monkeypatch.setattr("RAG.indexing._create_persistent_client", lambda index_dir: client)
    monkeypatch.setattr(
        "RAG.indexing._embed_texts",
        lambda texts, model_name, task_type, api_key_env_vars, project_root: [
            [float(index)] for index, _ in enumerate(texts, start=1)
        ],
    )

    config = RAGConfig(project_root=tmp_path)

    first_index = load_or_build_knowledge_index(config)
    first_collection = client.collections[config.collection_name]
    assert len(first_collection.add_batches) == 1
    assert config.manifest_path.exists()

    second_index = load_or_build_knowledge_index(config)
    second_collection = client.collections[config.collection_name]

    assert first_index.retrieve("congestion", top_k=1)[0].source_path == "guide.txt"
    assert second_index.retrieve("congestion", top_k=1)[0].source_path == "guide.txt"
    assert len(second_collection.add_batches) == 1


def test_load_or_build_knowledge_index_rebuilds_after_document_change(monkeypatch, tmp_path) -> None:
    documents_dir = tmp_path / "data" / "knowledge_base" / "documents"
    documents_dir.mkdir(parents=True)
    guide_path = documents_dir / "guide.txt"
    guide_path.write_text("Initial content for the guide.", encoding="utf-8")

    client = FakeClient()
    monkeypatch.setattr("RAG.indexing._create_persistent_client", lambda index_dir: client)
    monkeypatch.setattr(
        "RAG.indexing._embed_texts",
        lambda texts, model_name, task_type, api_key_env_vars, project_root: [
            [float(index)] for index, _ in enumerate(texts, start=1)
        ],
    )

    config = RAGConfig(project_root=tmp_path)
    load_or_build_knowledge_index(config)

    first_batch_count = len(client.collections[config.collection_name].add_batches)
    guide_path.write_text("Updated content for the guide with new troubleshooting details.", encoding="utf-8")

    load_or_build_knowledge_index(config)
    second_batch_count = len(client.collections[config.collection_name].add_batches)

    assert first_batch_count == 1
    assert second_batch_count == 1
    assert client.collections[config.collection_name].add_batches[0]["documents"][0].startswith(
        "Updated content"
    )
