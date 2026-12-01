from __future__ import annotations

import logging
from typing import Any

import jsonschema
import litellm
from celery import Task, chain, shared_task
from django.contrib.postgres.search import SearchVector
from django.core.files.storage import default_storage
from django.db import transaction
from django.utils import timezone

from apps.ingestion.chunkers import chunk_markdown
from apps.ingestion.models import Document, DocumentChunk, DocumentComment, DocumentHistoryRecord
from apps.ingestion.parsers import parse_file_to_markdown, parse_url_to_markdown
from apps.ingestion.storage import cleanup_temp_files, get_local_path, read_bytes, read_text, save_text
from apps.llm_gateway.client import llm_gateway
from apps.llm_gateway.models import LLMUsageLog
from apps.llm_gateway.prompts import (
    build_extraction_messages,
    build_history_semantic_gate_messages,
    build_semantic_gate_messages,
    build_topic_suggestion_messages,
)
from apps.quarantine.models import QuarantineReview
from apps.topics.models import Topic

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 64


class _IngestionTask(Task):
    """Marks the Document as FAILED with error details when retries are exhausted."""

    def on_failure(self, exc: Exception, task_id: str, args: tuple[Any, ...], kwargs: dict[str, Any], einfo: Any) -> None:
        document_id = args[0] if args else kwargs.get("document_id")
        if document_id:
            Document.objects.filter(id=document_id).update(
                status=Document.Status.FAILED,
                validation_report={"stage": self.name, "error": str(exc)},
            )
        super().on_failure(exc, task_id, args, kwargs, einfo)


class _CommentTask(Task):
    """Marks the DocumentComment as FAILED with error details when retries are exhausted."""

    def on_failure(self, exc: Exception, task_id: str, args: tuple[Any, ...], kwargs: dict[str, Any], einfo: Any) -> None:
        comment_id = args[0] if args else kwargs.get("comment_id")
        if comment_id:
            DocumentComment.objects.filter(id=comment_id).update(
                status=DocumentComment.Status.FAILED,
                validation_report={"stage": self.name, "error": str(exc)},
            )
        super().on_failure(exc, task_id, args, kwargs, einfo)


class _HistoryTask(Task):
    """Marks the DocumentHistoryRecord as FAILED with error details when retries are exhausted."""

    def on_failure(self, exc: Exception, task_id: str, args: tuple[Any, ...], kwargs: dict[str, Any], einfo: Any) -> None:
        history_record_id = args[0] if args else kwargs.get("history_record_id")
        if history_record_id:
            DocumentHistoryRecord.objects.filter(id=history_record_id).update(
                status=DocumentHistoryRecord.Status.FAILED,
                validation_report={"stage": self.name, "error": str(exc)},
            )
        super().on_failure(exc, task_id, args, kwargs, einfo)


def dispatch_ingestion_pipeline(document_id: str) -> None:
    workflow = chain(
        parse_document_task.s(document_id).set(queue="parsing"),
        validate_and_extract_task.s().set(queue="llm_io"),
        index_document_task.s().set(queue="indexing"),
    )
    workflow.apply_async()


def dispatch_validation_and_index(document_id: str) -> None:
    workflow = chain(
        validate_and_extract_task.s(document_id).set(queue="llm_io"),
        index_document_task.s().set(queue="indexing"),
    )
    workflow.apply_async()


def dispatch_index_only(document_id: str) -> None:
    index_document_task.apply_async(args=[document_id], queue="indexing")


def run_ingestion_pipeline_sync(document_id: str) -> str | None:
    """Execute parse -> validate_and_extract -> index synchronously in-process (for Admin debugging)."""
    parsed_id = parse_document_task.run(document_id)
    validated_id = validate_and_extract_task.run(parsed_id)
    if validated_id is None:
        return None
    return index_document_task.run(validated_id)


def dispatch_comment_index(comment_id: str) -> None:
    index_comment_task.apply_async(args=[comment_id], queue="indexing")


def run_comment_index_sync(comment_id: str) -> str | None:
    return index_comment_task.run(comment_id)


def dispatch_history_pipeline(history_record_id: str) -> None:
    workflow = chain(
        validate_history_record_task.s(history_record_id).set(queue="llm_io"),
        index_history_record_task.s().set(queue="indexing"),
    )
    workflow.apply_async()


def dispatch_history_index_only(history_record_id: str) -> None:
    index_history_record_task.apply_async(args=[history_record_id], queue="indexing")


def run_history_pipeline_sync(history_record_id: str) -> str | None:
    validated_id = validate_history_record_task.run(history_record_id)
    if validated_id is None:
        return None
    return index_history_record_task.run(validated_id)


@shared_task(bind=True, max_retries=2, default_retry_delay=5)
def parse_document_task(self: Any, document_id: str) -> str:
    doc = Document.objects.select_related("tenant", "topic").get(id=document_id)
    if doc.normalized_storage_key and default_storage.exists(doc.normalized_storage_key):
        return str(doc.id)

    doc.status = Document.Status.PARSING
    doc.save(update_fields=["status", "updated_at"])

    try:
        if doc.source_type == Document.SourceType.URL:
            markdown_text = parse_url_to_markdown(doc.source_uri)
        elif doc.source_type == Document.SourceType.TEXT:
            local_path = get_local_path(doc.raw_storage_key)
            if local_path is not None:
                markdown_text = local_path.read_text(encoding="utf-8", errors="replace").strip()
            else:
                markdown_text = read_text(doc.raw_storage_key).strip()
        else:
            local_path = get_local_path(doc.raw_storage_key)
            if local_path is not None:
                markdown_text = parse_file_to_markdown(doc.source_uri, file_path=local_path)
            else:
                raw_bytes = read_bytes(doc.raw_storage_key)
                markdown_text = parse_file_to_markdown(doc.source_uri, content=raw_bytes)

        normalized_key = f"tenants/{doc.tenant_id}/topics/{doc.topic_id}/documents/{doc.id}/normalized.md"
        saved_key = save_text(normalized_key, markdown_text)
        doc.normalized_storage_key = saved_key
        doc.save(update_fields=["normalized_storage_key", "updated_at"])
        # Raw temp file is no longer needed once normalized Markdown is written
        cleanup_temp_files(doc.raw_storage_key)
        return str(doc.id)
    except Exception as exc:
        doc.status = Document.Status.FAILED
        doc.validation_report = {"stage": "parsing", "error": str(exc)}
        doc.save(update_fields=["status", "validation_report", "updated_at"])
        raise


_RETRYABLE_LLM_ERRORS = (
    litellm.RateLimitError,
    litellm.APIConnectionError,
    litellm.Timeout,
    litellm.BadGatewayError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
)


@shared_task(
    bind=True,
    base=_IngestionTask,
    autoretry_for=_RETRYABLE_LLM_ERRORS,
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def validate_and_extract_task(self: Any, document_id: str | None) -> str | None:
    if not document_id:
        return None

    doc = Document.objects.select_related("tenant", "topic").get(id=document_id)
    topic = doc.topic
    tenant = doc.tenant

    doc.status = Document.Status.VALIDATING
    doc.save(update_fields=["status", "updated_at"])

    markdown_text = read_text(doc.normalized_storage_key)

    # 1. Semantic Gatekeeping
    gate_result = llm_gateway.complete_json(
        tenant=tenant,
        topic=topic,
        operation=LLMUsageLog.Operation.SEMANTIC_GATE,
        messages=build_semantic_gate_messages(topic, markdown_text),
        role="extraction",
    )
    is_on_topic = bool(gate_result.get("is_on_topic", False))
    confidence_score = float(gate_result.get("confidence_score", 0.0))
    rationale = str(gate_result.get("rationale", ""))
    semantic_passed = is_on_topic and confidence_score >= topic.min_semantic_score

    # 2. LLM-Assisted Structured Metadata Extraction
    proposed_metadata: dict[str, Any] = {}
    schema_errors: list[str] = []
    schema_passed = True

    if topic.metadata_schema:
        try:
            proposed_metadata = llm_gateway.complete_json(
                tenant=tenant,
                topic=topic,
                operation=LLMUsageLog.Operation.EXTRACTION,
                messages=build_extraction_messages(topic, markdown_text),
                role="extraction",
                response_schema=topic.metadata_schema,
            )
            jsonschema.validate(
                instance=proposed_metadata,
                schema=topic.metadata_schema,
                cls=jsonschema.Draft202012Validator,
            )
        except (jsonschema.ValidationError, ValueError) as exc:
            schema_passed = False
            schema_errors.append(str(getattr(exc, "message", str(exc))))

    report: dict[str, Any] = {
        "semantic_gate": {
            "passed": semantic_passed,
            "is_on_topic": is_on_topic,
            "confidence_score": confidence_score,
            "min_required": topic.min_semantic_score,
            "rationale": rationale,
        },
        "schema_validation": {
            "passed": schema_passed,
            "schema_version": topic.schema_version,
            "errors": schema_errors,
        },
    }

    doc.semantic_score = confidence_score
    doc.schema_version_applied = topic.schema_version
    doc.validation_report = report

    # 3. Policy Gate
    if semantic_passed and schema_passed:
        doc.extracted_metadata = proposed_metadata
        doc.save(
            update_fields=[
                "semantic_score",
                "schema_version_applied",
                "extracted_metadata",
                "validation_report",
                "updated_at",
            ]
        )
        return str(doc.id)

    if not semantic_passed and not schema_passed:
        failure_type = QuarantineReview.FailureType.BOTH
    elif not semantic_passed:
        failure_type = QuarantineReview.FailureType.SEMANTIC_MISMATCH
    else:
        failure_type = QuarantineReview.FailureType.SCHEMA_VALIDATION

    if topic.failure_policy == Topic.FailurePolicy.STRICT_REJECT:
        doc.status = Document.Status.REJECTED
        doc.save(
            update_fields=[
                "status",
                "semantic_score",
                "schema_version_applied",
                "validation_report",
                "updated_at",
            ]
        )
        cleanup_temp_files(doc.raw_storage_key, doc.normalized_storage_key)
        return None

    # Quarantine flow: optionally suggest alternative topics on semantic mismatch
    suggested_topics: list[dict[str, Any]] = []
    if not semantic_passed:
        other_topics = list(
            Topic.objects.for_tenant(tenant).filter(is_active=True).exclude(id=topic.id)
        )
        if other_topics:
            try:
                suggestion_resp = llm_gateway.complete_json(
                    tenant=tenant,
                    topic=topic,
                    operation=LLMUsageLog.Operation.SEMANTIC_GATE,
                    messages=build_topic_suggestion_messages(other_topics, markdown_text),
                    role="extraction",
                )
                raw_suggestions = suggestion_resp.get("suggested_topics", [])
                if isinstance(raw_suggestions, list):
                    suggested_topics = raw_suggestions
            except Exception as exc:
                logger.warning("Failed to compute suggested_topics for document %s: %s", doc.id, exc)

    doc.status = Document.Status.QUARANTINED
    doc.save(
        update_fields=[
            "status",
            "semantic_score",
            "schema_version_applied",
            "validation_report",
            "updated_at",
        ]
    )
    QuarantineReview.objects.update_or_create(
        document=doc,
        defaults={
            "tenant": tenant,
            "failure_type": failure_type,
            "suggested_topics": suggested_topics,
            "proposed_metadata": proposed_metadata,
            "resolution": QuarantineReview.Resolution.PENDING,
            "resolution_notes": "",
            "resolved_at": None,
        },
    )
    return None


@shared_task(
    bind=True,
    base=_IngestionTask,
    autoretry_for=_RETRYABLE_LLM_ERRORS,
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def index_document_task(self: Any, document_id: str | None) -> str | None:
    if not document_id:
        return None

    doc = Document.objects.select_related("tenant", "topic").get(id=document_id)
    doc.status = Document.Status.INDEXING
    doc.save(update_fields=["status", "updated_at"])

    markdown_text = read_text(doc.normalized_storage_key)
    chunk_items = chunk_markdown(markdown_text, doc.topic.chunking_config)

    embeddings: list[list[float]] = []
    for start in range(0, len(chunk_items), EMBEDDING_BATCH_SIZE):
        batch = [c.content for c in chunk_items[start : start + EMBEDDING_BATCH_SIZE]]
        embeddings.extend(
            llm_gateway.embed_texts(tenant=doc.tenant, topic=doc.topic, texts=batch)
        )

    chunk_models = [
        DocumentChunk(
            tenant=doc.tenant,
            topic=doc.topic,
            document=doc,
            chunk_type=DocumentChunk.ChunkType.DOCUMENT,
            chunk_index=item.chunk_index,
            content=item.content,
            token_count=item.token_count,
            embedding=vec,
            metadata={
                **doc.extracted_metadata,
                "heading": item.heading,
                "page": item.page,
            },
        )
        for item, vec in zip(chunk_items, embeddings, strict=True)
    ]

    reindex_history_id: str | None = None
    with transaction.atomic():
        prior_chunks = list(
            DocumentChunk.objects.for_tenant(doc.tenant)
            .filter(document=doc, chunk_type=DocumentChunk.ChunkType.DOCUMENT)
            .order_by("chunk_index")
        )
        if prior_chunks:
            prior_text = "\n\n".join(c.content for c in prior_chunks)[:16000]
            prior_meta = dict(prior_chunks[0].metadata) if prior_chunks[0].metadata else {}
            reindex_record = DocumentHistoryRecord.objects.create(
                tenant=doc.tenant,
                topic=doc.topic,
                document=doc,
                record_type=DocumentHistoryRecord.RecordType.DOCUMENT_REINDEXED,
                event_date=timezone.now(),
                title=f"Re-indexed: {doc.source_uri}"[:255],
                content=prior_text,
                snapshot={
                    "prior_chunk_count": len(prior_chunks),
                    "prior_metadata": prior_meta,
                    "new_metadata": doc.extracted_metadata,
                    "schema_version": doc.schema_version_applied,
                },
                status=DocumentHistoryRecord.Status.PENDING,
            )
            reindex_history_id = str(reindex_record.id)

        DocumentChunk.objects.for_tenant(doc.tenant).filter(
            document=doc, chunk_type=DocumentChunk.ChunkType.DOCUMENT
        ).delete()
        if chunk_models:
            DocumentChunk.objects.bulk_create(chunk_models)
            DocumentChunk.objects.for_tenant(doc.tenant).filter(
                document=doc, chunk_type=DocumentChunk.ChunkType.DOCUMENT
            ).update(search_vector=SearchVector("content", config="english"))
        doc.status = Document.Status.INDEXED
        doc.save(update_fields=["status", "updated_at"])

    cleanup_temp_files(doc.raw_storage_key, doc.normalized_storage_key)
    if reindex_history_id:
        dispatch_history_pipeline(reindex_history_id)
    return str(doc.id)


@shared_task(
    bind=True,
    base=_CommentTask,
    autoretry_for=_RETRYABLE_LLM_ERRORS,
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def index_comment_task(self: Any, comment_id: str | None) -> str | None:
    if not comment_id:
        return None

    comment = DocumentComment.objects.select_related("tenant", "topic", "document").get(id=comment_id)
    doc = comment.document
    comment.status = DocumentComment.Status.INDEXING
    comment.save(update_fields=["status", "updated_at"])

    header_parts = [f"Comment on {doc.source_uri}"]
    if comment.author:
        header_parts.append(f"by {comment.author}")
    header_parts.append(comment.created_at.strftime("%Y-%m-%d %H:%M UTC"))
    formatted = f"[{' | '.join(header_parts)}]\n\n{comment.content.strip()}"

    chunk_items = chunk_markdown(formatted, doc.topic.chunking_config)
    embeddings: list[list[float]] = []
    for start in range(0, len(chunk_items), EMBEDDING_BATCH_SIZE):
        batch = [c.content for c in chunk_items[start : start + EMBEDDING_BATCH_SIZE]]
        embeddings.extend(
            llm_gateway.embed_texts(tenant=comment.tenant, topic=comment.topic, texts=batch)
        )

    chunk_models = [
        DocumentChunk(
            tenant=comment.tenant,
            topic=comment.topic,
            document=doc,
            chunk_type=DocumentChunk.ChunkType.COMMENT,
            comment=comment,
            chunk_index=item.chunk_index,
            content=item.content,
            token_count=item.token_count,
            embedding=vec,
            metadata={
                **doc.extracted_metadata,
                **comment.metadata,
                "chunk_type": "comment",
                "comment_id": str(comment.id),
                "author": comment.author,
                "created_at": comment.created_at.isoformat(),
            },
        )
        for item, vec in zip(chunk_items, embeddings, strict=True)
    ]

    with transaction.atomic():
        DocumentChunk.objects.for_tenant(comment.tenant).filter(comment=comment).delete()
        if chunk_models:
            DocumentChunk.objects.bulk_create(chunk_models)
            DocumentChunk.objects.for_tenant(comment.tenant).filter(comment=comment).update(
                search_vector=SearchVector("content", config="english")
            )
        comment.status = DocumentComment.Status.INDEXED
        comment.validation_report = {}
        comment.save(update_fields=["status", "validation_report", "updated_at"])

    return str(comment.id)


@shared_task(
    bind=True,
    base=_HistoryTask,
    autoretry_for=_RETRYABLE_LLM_ERRORS,
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def validate_history_record_task(self: Any, history_record_id: str | None) -> str | None:
    if not history_record_id:
        return None

    record = DocumentHistoryRecord.objects.select_related("tenant", "topic", "document").get(
        id=history_record_id
    )
    topic = record.topic
    tenant = record.tenant
    doc = record.document

    record.status = DocumentHistoryRecord.Status.VALIDATING
    record.save(update_fields=["status", "updated_at"])

    gate_result = llm_gateway.complete_json(
        tenant=tenant,
        topic=topic,
        operation=LLMUsageLog.Operation.SEMANTIC_GATE,
        messages=build_history_semantic_gate_messages(topic, doc, record),
        role="extraction",
    )
    is_on_topic = bool(gate_result.get("is_on_topic", False))
    confidence_score = float(gate_result.get("confidence_score", 0.0))
    rationale = str(gate_result.get("rationale", ""))
    semantic_passed = is_on_topic and confidence_score >= topic.min_semantic_score

    report: dict[str, Any] = {
        "semantic_gate": {
            "passed": semantic_passed,
            "is_on_topic": is_on_topic,
            "confidence_score": confidence_score,
            "min_required": topic.min_semantic_score,
            "rationale": rationale,
        }
    }

    record.semantic_score = confidence_score
    record.validation_report = report

    if semantic_passed:
        record.save(update_fields=["semantic_score", "validation_report", "updated_at"])
        return str(record.id)

    if topic.failure_policy == Topic.FailurePolicy.STRICT_REJECT:
        record.status = DocumentHistoryRecord.Status.REJECTED
    else:
        record.status = DocumentHistoryRecord.Status.QUARANTINED
    record.save(update_fields=["status", "semantic_score", "validation_report", "updated_at"])
    return None


@shared_task(
    bind=True,
    base=_HistoryTask,
    autoretry_for=_RETRYABLE_LLM_ERRORS,
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def index_history_record_task(self: Any, history_record_id: str | None) -> str | None:
    if not history_record_id:
        return None

    record = DocumentHistoryRecord.objects.select_related("tenant", "topic", "document").get(
        id=history_record_id
    )
    doc = record.document
    record.status = DocumentHistoryRecord.Status.INDEXING
    record.save(update_fields=["status", "updated_at"])

    effective_dt = record.event_date or record.created_at
    date_str = effective_dt.strftime("%Y-%m-%d %H:%M UTC")
    header = f"[History ({record.record_type}) on {doc.source_uri} | {date_str}]"
    title_line = f"\n# {record.title.strip()}\n" if record.title.strip() else "\n"
    formatted = f"{header}{title_line}\n{record.content.strip()}"

    chunk_items = chunk_markdown(formatted, doc.topic.chunking_config)
    embeddings: list[list[float]] = []
    for start in range(0, len(chunk_items), EMBEDDING_BATCH_SIZE):
        batch = [c.content for c in chunk_items[start : start + EMBEDDING_BATCH_SIZE]]
        embeddings.extend(
            llm_gateway.embed_texts(tenant=record.tenant, topic=record.topic, texts=batch)
        )

    chunk_models = [
        DocumentChunk(
            tenant=record.tenant,
            topic=record.topic,
            document=doc,
            chunk_type=DocumentChunk.ChunkType.HISTORY,
            history_record=record,
            chunk_index=item.chunk_index,
            content=item.content,
            token_count=item.token_count,
            embedding=vec,
            metadata={
                **doc.extracted_metadata,
                "chunk_type": "history",
                "history_record_id": str(record.id),
                "record_type": record.record_type,
                "event_date": effective_dt.isoformat(),
                "title": record.title,
                "actor": record.actor,
            },
        )
        for item, vec in zip(chunk_items, embeddings, strict=True)
    ]

    with transaction.atomic():
        DocumentChunk.objects.for_tenant(record.tenant).filter(history_record=record).delete()
        if chunk_models:
            DocumentChunk.objects.bulk_create(chunk_models)
            DocumentChunk.objects.for_tenant(record.tenant).filter(history_record=record).update(
                search_vector=SearchVector("content", config="english")
            )
        record.status = DocumentHistoryRecord.Status.INDEXED
        record.save(update_fields=["status", "updated_at"])

    return str(record.id)
