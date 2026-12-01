from __future__ import annotations

import json
from collections.abc import Iterator

from django.http import StreamingHttpResponse

from apps.ingestion.models import DocumentComment, DocumentHistoryRecord
from apps.llm_gateway.client import llm_gateway
from apps.llm_gateway.models import LLMUsageLog
from apps.llm_gateway.prompts import build_synthesis_messages
from apps.retrieval.schemas import RetrievedChunkOut, SynthesizeRequest, SynthesizeResponse
from apps.retrieval.search import hybrid_search
from apps.tenancy.models import Tenant


def _collect_supplementary_context(
    tenant: Tenant,
    citations: list[RetrievedChunkOut],
    *,
    max_comments: int,
    max_history: int,
) -> list[dict[str, str]]:
    if not citations or (max_comments <= 0 and max_history <= 0):
        return []

    doc_ids = list(dict.fromkeys(c.document_id for c in citations))
    seen_comment_ids = {c.comment_id for c in citations if c.comment_id is not None}
    seen_history_ids = {c.history_record_id for c in citations if c.history_record_id is not None}

    items: list[dict[str, str]] = []

    if max_comments > 0:
        comments_qs = (
            DocumentComment.objects.for_tenant(tenant)
            .filter(document_id__in=doc_ids, status=DocumentComment.Status.INDEXED)
            .exclude(id__in=seen_comment_ids)
            .select_related("document")
            .order_by("-created_at")[:max_comments]
        )
        for comment in comments_qs:
            items.append(
                {
                    "kind": "COMMENT",
                    "source_uri": comment.document.source_uri,
                    "author": comment.author,
                    "date": comment.created_at.isoformat(),
                    "content": comment.content,
                }
            )

    if max_history > 0:
        history_qs = (
            DocumentHistoryRecord.objects.for_tenant(tenant)
            .filter(document_id__in=doc_ids, status=DocumentHistoryRecord.Status.INDEXED)
            .exclude(id__in=seen_history_ids)
            .select_related("document")
            .order_by("-event_date", "-created_at")[:max_history]
        )
        for rec in history_qs:
            effective_dt = rec.event_date or rec.created_at
            items.append(
                {
                    "kind": "HISTORY",
                    "record_type": rec.record_type,
                    "source_uri": rec.document.source_uri,
                    "title": rec.title,
                    "author": rec.actor,
                    "date": effective_dt.isoformat(),
                    "content": rec.content,
                }
            )

    return items


def synthesize_answer(
    tenant: Tenant, request_data: SynthesizeRequest
) -> SynthesizeResponse | StreamingHttpResponse:
    topics, citations = hybrid_search(tenant, request_data)
    primary_topic = topics[0] if len(topics) == 1 else None

    chunk_dicts = [
        {
            "chunk_id": str(c.chunk_id),
            "topic_name": c.topic_name,
            "source_uri": c.source_uri,
            "chunk_type": c.chunk_type,
            "metadata": c.metadata,
            "content": c.content,
        }
        for c in citations
    ]
    supplementary_context = (
        _collect_supplementary_context(
            tenant,
            citations,
            max_comments=request_data.max_context_comments,
            max_history=request_data.max_context_history,
        )
        if request_data.expand_document_context
        else []
    )
    messages = build_synthesis_messages(
        query=request_data.query,
        chunks=chunk_dicts,
        topics=topics,
        tenant=tenant,
        supplementary_context=supplementary_context,
    )

    if request_data.stream:
        def event_stream() -> Iterator[str]:
            citations_payload = [c.model_dump(mode="json") for c in citations]
            yield f"data: {json.dumps({'type': 'citations', 'citations': citations_payload})}\n\n"
            for delta in llm_gateway.stream_text(
                tenant=tenant,
                topic=primary_topic,
                operation=LLMUsageLog.Operation.SYNTHESIS,
                messages=messages,
                role="synthesis",
            ):
                yield f"data: {json.dumps({'type': 'delta', 'content': delta})}\n\n"
            yield "data: [DONE]\n\n"

        response = StreamingHttpResponse(event_stream(), content_type="text/event-stream")
        response["Cache-Control"] = "no-cache"
        return response

    answer = llm_gateway.complete_text(
        tenant=tenant,
        topic=primary_topic,
        operation=LLMUsageLog.Operation.SYNTHESIS,
        messages=messages,
        role="synthesis",
    )
    return SynthesizeResponse(answer=answer, citations=citations)
