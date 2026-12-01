from __future__ import annotations

import json
from typing import Any

from apps.tenancy.models import Tenant
from apps.topics.models import Topic

MAX_PROMPT_DOC_CHARS = 24000


def build_semantic_gate_messages(topic: Topic, markdown_text: str) -> list[dict[str, str]]:
    truncated = markdown_text[:MAX_PROMPT_DOC_CHARS]
    system_prompt = (
        "You are a strict semantic gatekeeper for a multi-tenant knowledge base.\n"
        "Evaluate whether the provided document belongs to the target Topic based on its "
        "description, glossary, and inclusion/exclusion rules.\n"
        "Respond ONLY with a valid JSON object matching this exact structure:\n"
        '{"is_on_topic": boolean, "confidence_score": number_between_0_and_1, "rationale": string}'
    )
    user_prompt = (
        f"Topic Name: {topic.name}\n"
        f"System Description: {topic.system_description}\n"
        f"Glossary: {json.dumps(topic.glossary)}\n"
        f"Semantic Rules: {json.dumps(topic.semantic_rules)}\n"
        f"Minimum Semantic Score Threshold: {topic.min_semantic_score}\n\n"
        f"Document Content:\n{truncated}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_topic_suggestion_messages(
    candidate_topics: list[Topic], markdown_text: str
) -> list[dict[str, str]]:
    truncated = markdown_text[:12000]
    topic_summaries = [
        {
            "topic_id": str(t.id),
            "slug": t.slug,
            "name": t.name,
            "system_description": t.system_description,
            "semantic_rules": t.semantic_rules,
        }
        for t in candidate_topics
    ]
    system_prompt = (
        "You classify a rejected document against alternative Topics within the same tenant.\n"
        "Return up to 3 best-matching candidate topics as JSON:\n"
        '{"suggested_topics": [{"topic_id": string, "slug": string, "confidence": number, "reason": string}]}'
    )
    user_prompt = (
        f"Candidate Topics:\n{json.dumps(topic_summaries, indent=2)}\n\n"
        f"Document Content:\n{truncated}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_extraction_messages(topic: Topic, markdown_text: str) -> list[dict[str, str]]:
    truncated = markdown_text[:MAX_PROMPT_DOC_CHARS]
    system_prompt = (
        "You are a structured metadata extractor.\n"
        "Extract metadata from the document that strictly conforms to the provided JSON Schema "
        "(Draft 2020-12). Return ONLY valid JSON with no markdown fences or commentary."
    )
    user_prompt = (
        f"Topic: {topic.name}\n"
        f"Glossary: {json.dumps(topic.glossary)}\n"
        f"Target JSON Schema:\n{json.dumps(topic.metadata_schema, indent=2)}\n\n"
        f"Document Content:\n{truncated}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_history_semantic_gate_messages(
    topic: Topic,
    document: Any,
    history_record: Any,
) -> list[dict[str, str]]:
    truncated = (history_record.content or "")[:MAX_PROMPT_DOC_CHARS]
    event_date_str = (
        history_record.event_date.isoformat() if getattr(history_record, "event_date", None) else "unspecified"
    )
    system_prompt = (
        "You are a strict semantic gatekeeper for a multi-tenant knowledge base.\n"
        "Evaluate whether the provided historical record for an existing document belongs to the target Topic "
        "based on its description, glossary, inclusion/exclusion rules, and parent document context.\n"
        "Respond ONLY with a valid JSON object matching this exact structure:\n"
        '{"is_on_topic": boolean, "confidence_score": number_between_0_and_1, "rationale": string}'
    )
    user_prompt = (
        f"Topic Name: {topic.name}\n"
        f"System Description: {topic.system_description}\n"
        f"Glossary: {json.dumps(topic.glossary)}\n"
        f"Semantic Rules: {json.dumps(topic.semantic_rules)}\n"
        f"Minimum Semantic Score Threshold: {topic.min_semantic_score}\n\n"
        f"Parent Document Source: {document.source_uri}\n"
        f"Parent Document Metadata: {json.dumps(document.extracted_metadata)}\n\n"
        f"History Record Type: {history_record.record_type}\n"
        f"Event Date: {event_date_str}\n"
        f"Title: {history_record.title or '(none)'}\n"
        f"History Content:\n{truncated}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_synthesis_messages(
    query: str,
    chunks: list[dict[str, Any]],
    topics: list[Topic],
    tenant: Tenant,
    supplementary_context: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    def _format_chunk_header(c: dict[str, Any], include_topic: bool) -> str:
        parts: list[str] = []
        if include_topic:
            parts.append(f"Topic: {c['topic_name']}")
        parts.append(f"Source: {c['source_uri']}")
        parts.append(f"Chunk: {c['chunk_id']}")
        chunk_type = c.get("chunk_type") or "DOCUMENT"
        meta = c.get("metadata") or {}
        if chunk_type == "COMMENT":
            parts.append("Type: COMMENT")
            if meta.get("author"):
                parts.append(f"Author: {meta['author']}")
            if meta.get("created_at"):
                parts.append(f"Date: {meta['created_at']}")
        elif chunk_type == "HISTORY":
            parts.append("Type: HISTORY")
            if meta.get("record_type"):
                parts.append(f"Record: {meta['record_type']}")
            if meta.get("event_date"):
                parts.append(f"Event Date: {meta['event_date']}")
        return f"[{' | '.join(parts)}]"

    context_guidance = (
        "When comments or historical records are provided alongside a document, treat newer comments and "
        "dated history records as authoritative updates or historical context that may clarify or supersede "
        "earlier document details."
    )

    if len(topics) == 1:
        topic = topics[0]
        base_prompt = topic.synthesis_prompt or (
            "You are a grounded assistant. Answer the user's question using ONLY the provided context chunks. "
            "Cite chunk IDs inline and state clearly if the context does not contain enough information."
        )
        system_prompt = (
            f"{base_prompt}\n\n"
            f"{context_guidance}\n\n"
            f"Topic Context: {topic.system_description}\n"
            f"Glossary: {json.dumps(topic.glossary)}"
        )
        context_lines = [
            f"{_format_chunk_header(c, include_topic=False)}\n{c['content']}"
            for c in chunks
        ]
    else:
        base_prompt = tenant.default_synthesis_prompt or (
            "You are a grounded multi-topic assistant. Answer the user's question using ONLY the provided context. "
            "Attribute every fact to its Topic, Source, and Chunk ID, and explicitly flag any cross-topic conflicts."
        )
        merged_glossary: dict[str, Any] = {}
        for t in topics:
            merged_glossary.update(t.glossary)
        system_prompt = (
            f"{base_prompt}\n\n"
            f"{context_guidance}\n\n"
            f"Merged Glossary: {json.dumps(merged_glossary)}"
        )
        context_lines = [
            f"{_format_chunk_header(c, include_topic=True)}\n{c['content']}"
            for c in chunks
        ]

    context_block = "\n\n---\n\n".join(context_lines) if context_lines else "(No matching context chunks found.)"
    user_prompt = f"Question:\n{query}\n\nRetrieved Context:\n{context_block}"

    if supplementary_context:
        supp_lines: list[str] = []
        for item in supplementary_context:
            header_parts = [f"Source: {item['source_uri']}", f"Type: {item['kind']}"]
            if item.get("record_type"):
                header_parts.append(f"Record: {item['record_type']}")
            if item.get("author"):
                header_parts.append(f"Author: {item['author']}")
            if item.get("date"):
                header_parts.append(f"Date: {item['date']}")
            if item.get("title"):
                header_parts.append(f"Title: {item['title']}")
            supp_lines.append(f"[{' | '.join(header_parts)}]\n{item['content']}")
        supp_block = "\n\n---\n\n".join(supp_lines)
        user_prompt += f"\n\nSupplementary Document Context (Recent Comments & History):\n{supp_block}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
