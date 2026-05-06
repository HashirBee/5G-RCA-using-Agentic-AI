from __future__ import annotations

from collections.abc import Iterator
import os

from RAG.config import RAGConfig
from RAG.env import load_project_env
from RAG.prompt import get_prompt_template


def build_prompt_text(
    predicted_class: str,
    description: str,
    context: str,
    query: str,
) -> str:
    prompt_template = get_prompt_template()
    prompt_value = prompt_template.format_prompt(
        **{
            "class": predicted_class,
            "description": description,
            "context": context,
            "query": query,
        }
    )
    return prompt_value.to_string()


def stream_grounded_response(
    config: RAGConfig,
    predicted_class: str,
    description: str,
    context: str,
    query: str,
) -> Iterator[str]:
    api_key = _resolve_api_key(config)
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "google-genai is required for Gemini generation. "
            "Install project dependencies before running fiveg-rag-infer."
        ) from exc

    client = genai.Client(api_key=api_key)
    prompt_text = build_prompt_text(
        predicted_class=predicted_class,
        description=description,
        context=context,
        query=query,
    )

    for chunk in client.models.generate_content_stream(
        model=config.llm_model,
        contents=prompt_text,
    ):
        text = getattr(chunk, "text", "")
        if text:
            yield text


def _resolve_api_key(config: RAGConfig) -> str:
    load_project_env(config.project_root)

    for env_var in config.gemini_api_key_env_vars:
        value = os.getenv(env_var)
        if value:
            return value

    expected = ", ".join(config.gemini_api_key_env_vars)
    raise EnvironmentError(
        f"Gemini API key not found. Set one of these environment variables: {expected}"
    )
