from __future__ import annotations

from dataclasses import dataclass

from RAG.indexing import PersistentKnowledgeIndex, RetrievedChunk


@dataclass(slots=True, frozen=True)
class RetrievedContext:
    query: str
    chunks: list[RetrievedChunk]
    prompt_context: str


def build_retrieval_query(
    predicted_class: str,
    description: str,
    operator_query: str = "",
) -> str:
    base_query = (
        f"5G fault class: {predicted_class}\n"
        f"Observed description: {description}"
    )
    if operator_query.strip():
        return f"{base_query}\nOperator context: {operator_query.strip()}"
    return base_query


def retrieve_grounding_context(
    index: PersistentKnowledgeIndex,
    predicted_class: str,
    description: str,
    operator_query: str,
    top_k: int,
) -> RetrievedContext:
    query = build_retrieval_query(predicted_class, description, operator_query)
    chunks = index.retrieve(query_text=query, top_k=top_k)
    return RetrievedContext(
        query=query,
        chunks=chunks,
        prompt_context=format_retrieved_chunks(chunks),
    )


def format_retrieved_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No knowledge-base context could be retrieved."

    sections: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        sections.append(
            "\n".join(
                [
                    f"[Reference {index}]",
                    f"Source: {chunk.source_path}",
                    chunk.content,
                ]
            )
        )
    return "\n\n".join(sections)
