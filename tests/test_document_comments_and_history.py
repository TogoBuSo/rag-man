from __future__ import annotations

import json
from typing import Any

import pytest
from django.test import Client

from apps.ingestion.models import Document, DocumentChunk, DocumentComment, DocumentHistoryRecord
from apps.ingestion.storage import save_text
from apps.ingestion.tasks import index_document_task
from apps.topics.models import Topic


def _ingest_text_document(
    client: Client,
    topic: Topic,
    auth_headers: dict[str, str],
    *,
    title: str = "SOC2 Security Policy",
    content: str = "All production systems require MFA and encrypted backups.",
) -> Document:
    resp = client.post(
        f"/api/v1/topics/{topic.id}/documents/text",
        data={"title": title, "content": content},
        **auth_headers,
    )
    assert resp.status_code == 202, resp.content
    doc_id = resp.json()["document_id"]
    doc = Document.objects.get(id=doc_id)
    assert doc.status == Document.Status.INDEXED
    return doc


@pytest.mark.django_db
def test_comment_lifecycle_skips_semantic_gate_and_creates_no_history(
    client: Client,
    topic_a: Topic,
    auth_headers_a: dict[str, str],
    mock_litellm: dict[str, Any],
) -> None:
    doc = _ingest_text_document(client, topic_a, auth_headers_a)
    assert DocumentHistoryRecord.objects.filter(document=doc).count() == 0

    # Even if semantic gate would reject, comments must persist and index directly without invoking the gate
    mock_litellm["gate_response"] = {"is_on_topic": False, "confidence_score": 0.05, "rationale": "Off-topic"}
    mock_litellm["captured_messages"].clear()

    create_resp = client.post(
        f"/api/v1/documents/{doc.id}/comments",
        data=json.dumps(
            {
                "content": "Clarification: hardware security keys are now mandatory for all admins.",
                "author": "sec-lead",
                "metadata": {"priority": "high"},
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )
    assert create_resp.status_code == 202, create_resp.content
    comment_id = create_resp.json()["id"]

    # No semantic gate LLM call was made
    assert len(mock_litellm["captured_messages"]) == 0

    comment = DocumentComment.objects.get(id=comment_id)
    assert comment.status == DocumentComment.Status.INDEXED
    assert DocumentHistoryRecord.objects.filter(document=doc).count() == 0

    comment_chunks = list(DocumentChunk.objects.filter(comment=comment))
    assert len(comment_chunks) >= 1
    assert all(c.chunk_type == DocumentChunk.ChunkType.COMMENT for c in comment_chunks)
    assert comment_chunks[0].metadata["author"] == "sec-lead"
    assert comment_chunks[0].metadata["priority"] == "high"
    # Inherits document extracted metadata
    assert comment_chunks[0].metadata["department"] == "security"

    # List comments
    list_resp = client.get(f"/api/v1/documents/{doc.id}/comments", **auth_headers_a)
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    # Update comment re-indexes chunks and still creates no history record
    patch_resp = client.patch(
        f"/api/v1/documents/{doc.id}/comments/{comment_id}",
        data=json.dumps({"content": "Updated clarification: YubiKeys required by Q4 2026."}),
        content_type="application/json",
        **auth_headers_a,
    )
    assert patch_resp.status_code == 202
    comment.refresh_from_db()
    assert comment.status == DocumentComment.Status.INDEXED
    updated_chunks = list(DocumentChunk.objects.filter(comment=comment))
    assert any("YubiKeys" in c.content for c in updated_chunks)
    assert DocumentHistoryRecord.objects.filter(document=doc).count() == 0

    # Delete comment cascades its chunks and creates no history record
    del_resp = client.delete(f"/api/v1/documents/{doc.id}/comments/{comment_id}", **auth_headers_a)
    assert del_resp.status_code == 204
    assert not DocumentComment.objects.filter(id=comment_id).exists()
    assert DocumentChunk.objects.filter(comment_id=comment_id).count() == 0
    assert DocumentHistoryRecord.objects.filter(document=doc).count() == 0


@pytest.mark.django_db
def test_history_record_requires_semantic_gate_and_handles_policies(
    client: Client,
    topic_a: Topic,
    auth_headers_a: dict[str, str],
    mock_litellm: dict[str, Any],
) -> None:
    doc = _ingest_text_document(client, topic_a, auth_headers_a)

    # 1. On-topic manual history record passes semantic gate and gets indexed
    mock_litellm["gate_response"] = {"is_on_topic": True, "confidence_score": 0.91, "rationale": "Relevant audit."}
    resp_ok = client.post(
        f"/api/v1/documents/{doc.id}/history",
        data=json.dumps(
            {
                "title": "2024 SOC2 Type II Audit",
                "content": "In 2024 the company passed SOC2 Type II with zero critical findings.",
                "event_date": "2024-11-15T00:00:00Z",
                "actor": "compliance-team",
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )
    assert resp_ok.status_code == 202, resp_ok.content
    rec_ok = DocumentHistoryRecord.objects.get(id=resp_ok.json()["id"])
    assert rec_ok.status == DocumentHistoryRecord.Status.INDEXED
    assert rec_ok.semantic_score == pytest.approx(0.91)
    assert rec_ok.record_type == DocumentHistoryRecord.RecordType.MANUAL
    hist_chunks = list(DocumentChunk.objects.filter(history_record=rec_ok))
    assert len(hist_chunks) >= 1
    assert hist_chunks[0].chunk_type == DocumentChunk.ChunkType.HISTORY

    # 2. Off-topic history record under QUARANTINE -> QUARANTINED (0 chunks), then approve-override -> INDEXED
    mock_litellm["gate_response"] = {"is_on_topic": False, "confidence_score": 0.2, "rationale": "Off-topic note."}
    resp_quar = client.post(
        f"/api/v1/documents/{doc.id}/history",
        data=json.dumps({"title": "Misc Note", "content": "Unrelated cafeteria menu update."}),
        content_type="application/json",
        **auth_headers_a,
    )
    assert resp_quar.status_code == 202
    rec_quar = DocumentHistoryRecord.objects.get(id=resp_quar.json()["id"])
    assert rec_quar.status == DocumentHistoryRecord.Status.QUARANTINED
    assert DocumentChunk.objects.filter(history_record=rec_quar).count() == 0

    approve_resp = client.post(
        f"/api/v1/documents/{doc.id}/history/{rec_quar.id}/approve",
        **auth_headers_a,
    )
    assert approve_resp.status_code == 202
    rec_quar.refresh_from_db()
    assert rec_quar.status == DocumentHistoryRecord.Status.INDEXED
    assert DocumentChunk.objects.filter(history_record=rec_quar).count() >= 1

    # 3. Off-topic history record under STRICT_REJECT -> REJECTED (0 chunks)
    topic_a.failure_policy = Topic.FailurePolicy.STRICT_REJECT
    topic_a.save(update_fields=["failure_policy"])
    resp_rej = client.post(
        f"/api/v1/documents/{doc.id}/history",
        data=json.dumps({"content": "Another unrelated baking recipe."}),
        content_type="application/json",
        **auth_headers_a,
    )
    assert resp_rej.status_code == 202
    rec_rej = DocumentHistoryRecord.objects.get(id=resp_rej.json()["id"])
    assert rec_rej.status == DocumentHistoryRecord.Status.REJECTED
    assert DocumentChunk.objects.filter(history_record=rec_rej).count() == 0


@pytest.mark.django_db
def test_document_reindex_creates_history_record_and_preserves_comment_and_history_chunks(
    client: Client,
    topic_a: Topic,
    auth_headers_a: dict[str, str],
    mock_litellm: dict[str, Any],
) -> None:
    doc = _ingest_text_document(
        client,
        topic_a,
        auth_headers_a,
        title="Incident Response Plan",
        content="Version 1: Notify security team within 4 hours of any breach.",
    )
    # Initial index does NOT create a history record
    assert DocumentHistoryRecord.objects.filter(document=doc).count() == 0

    # Add a comment before re-indexing
    comment_resp = client.post(
        f"/api/v1/documents/{doc.id}/comments",
        data=json.dumps({"content": "Keep PagerDuty escalation policy updated."}),
        content_type="application/json",
        **auth_headers_a,
    )
    assert comment_resp.status_code == 202
    comment_id = comment_resp.json()["id"]

    # Simulate re-indexing the document with updated normalized content
    norm_key = f"tenants/{doc.tenant_id}/topics/{doc.topic_id}/documents/{doc.id}/normalized.md"
    doc.normalized_storage_key = save_text(
        norm_key,
        "# Incident Response Plan\n\nVersion 2: Notify security team within 1 hour of any breach.",
    )
    doc.save(update_fields=["normalized_storage_key"])

    mock_litellm["gate_response"] = {"is_on_topic": True, "confidence_score": 0.95, "rationale": "On-topic."}
    index_document_task.run(str(doc.id))

    # Comment chunk is preserved!
    assert DocumentChunk.objects.filter(comment_id=comment_id, chunk_type=DocumentChunk.ChunkType.COMMENT).count() >= 1

    # Re-index created a DOCUMENT_REINDEXED history record capturing Version 1 and indexed it
    history_records = list(
        DocumentHistoryRecord.objects.filter(
            document=doc,
            record_type=DocumentHistoryRecord.RecordType.DOCUMENT_REINDEXED,
        )
    )
    assert len(history_records) == 1
    assert history_records[0].status == DocumentHistoryRecord.Status.INDEXED
    assert "Version 1" in history_records[0].content
    assert (
        DocumentChunk.objects.filter(
            history_record=history_records[0],
            chunk_type=DocumentChunk.ChunkType.HISTORY,
        ).count()
        >= 1
    )

    # Current DOCUMENT chunk has Version 2
    doc_chunks = list(DocumentChunk.objects.filter(document=doc, chunk_type=DocumentChunk.ChunkType.DOCUMENT))
    assert any("Version 2" in c.content for c in doc_chunks)


@pytest.mark.django_db
def test_retrieval_chunk_type_filtering_and_synthesis_context_expansion(
    client: Client,
    topic_a: Topic,
    auth_headers_a: dict[str, str],
    mock_litellm: dict[str, Any],
) -> None:
    doc = _ingest_text_document(
        client,
        topic_a,
        auth_headers_a,
        title="Encryption Standard",
        content="All customer databases must use AES-256 encryption at rest.",
    )
    client.post(
        f"/api/v1/documents/{doc.id}/comments",
        data=json.dumps(
            {
                "content": "Exception granted for legacy reporting archive until December 2026.",
                "author": "ciso",
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )
    client.post(
        f"/api/v1/documents/{doc.id}/history",
        data=json.dumps(
            {
                "title": "Prior 2022 Standard",
                "content": "Previously AES-128 was permitted for internal staging databases.",
                "event_date": "2022-06-01T00:00:00Z",
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )

    # Filter retrieval to COMMENT chunks only
    comment_only_resp = client.post(
        "/api/v1/rag/retrieve",
        data=json.dumps(
            {
                "query": "legacy reporting archive exception",
                "topic_ids": [str(topic_a.id)],
                "chunk_types": ["COMMENT"],
                "top_k": 5,
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )
    assert comment_only_resp.status_code == 200
    results = comment_only_resp.json()
    assert len(results) == 1
    assert results[0]["chunk_type"] == "COMMENT"
    assert results[0]["comment_id"] is not None

    # Synthesis restricted to DOCUMENT chunks with expand_document_context=True still pulls in comment & history
    mock_litellm["captured_messages"].clear()
    synth_resp = client.post(
        "/api/v1/rag/synthesize",
        data=json.dumps(
            {
                "query": "What is the database encryption standard?",
                "topic_ids": [str(topic_a.id)],
                "chunk_types": ["DOCUMENT"],
                "expand_document_context": True,
                "top_k": 3,
            }
        ),
        content_type="application/json",
        **auth_headers_a,
    )
    assert synth_resp.status_code == 200
    assert len(mock_litellm["captured_messages"]) == 1
    user_prompt = mock_litellm["captured_messages"][0][1]["content"]
    assert "Supplementary Document Context" in user_prompt
    assert "legacy reporting archive" in user_prompt
    assert "Prior 2022 Standard" in user_prompt


@pytest.mark.django_db
def test_comments_and_history_tenant_isolation(
    client: Client,
    topic_a: Topic,
    auth_headers_a: dict[str, str],
    auth_headers_b: dict[str, str],
    mock_litellm: dict[str, Any],
) -> None:
    doc = _ingest_text_document(client, topic_a, auth_headers_a)
    c_resp = client.post(
        f"/api/v1/documents/{doc.id}/comments",
        data=json.dumps({"content": "Tenant A private comment."}),
        content_type="application/json",
        **auth_headers_a,
    )
    h_resp = client.post(
        f"/api/v1/documents/{doc.id}/history",
        data=json.dumps({"content": "Tenant A private history."}),
        content_type="application/json",
        **auth_headers_a,
    )
    comment_id = c_resp.json()["id"]
    history_id = h_resp.json()["id"]

    # Tenant B gets 404 on every comment and history endpoint for Tenant A's document
    assert client.get(f"/api/v1/documents/{doc.id}/comments", **auth_headers_b).status_code == 404
    assert (
        client.post(
            f"/api/v1/documents/{doc.id}/comments",
            data=json.dumps({"content": "hijack"}),
            content_type="application/json",
            **auth_headers_b,
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/documents/{doc.id}/comments/{comment_id}", **auth_headers_b).status_code == 404
    assert client.get(f"/api/v1/documents/{doc.id}/history", **auth_headers_b).status_code == 404
    assert (
        client.post(
            f"/api/v1/documents/{doc.id}/history",
            data=json.dumps({"content": "hijack"}),
            content_type="application/json",
            **auth_headers_b,
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/documents/{doc.id}/history/{history_id}", **auth_headers_b).status_code == 404
