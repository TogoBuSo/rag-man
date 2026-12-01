from __future__ import annotations

import hashlib
import uuid
from typing import Any

from django import forms
from django.contrib import admin, messages
from django.db.models import Count, QuerySet
from django.http import HttpRequest
from django.utils import timezone
from django.utils.html import format_html

from apps.ingestion.models import Document, DocumentChunk, DocumentComment, DocumentHistoryRecord
from apps.ingestion.services import (
    approve_quarantined_history_record,
    collect_document_storage_keys,
    create_file_document,
    format_manual_text_markdown,
    reject_quarantined_history_record,
)
from apps.ingestion.storage import delete_key, save_bytes
from apps.ingestion.tasks import (
    dispatch_comment_index,
    dispatch_history_pipeline,
    dispatch_index_only,
    dispatch_ingestion_pipeline,
    run_comment_index_sync,
    run_history_pipeline_sync,
    run_ingestion_pipeline_sync,
)
from apps.topics.models import Topic


STATUS_COLORS: dict[str, str] = {
    Document.Status.PENDING: "#6c757d",
    Document.Status.PARSING: "#0dcaf0",
    Document.Status.VALIDATING: "#0d6efd",
    Document.Status.QUARANTINED: "#fd7e14",
    Document.Status.REJECTED: "#dc3545",
    Document.Status.INDEXING: "#6610f2",
    Document.Status.INDEXED: "#198754",
    Document.Status.FAILED: "#b02a37",
}


class MultipleFileInput(forms.ClearableFileInput):
    allow_multiple_selected = True


class MultipleFileField(forms.FileField):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("widget", MultipleFileInput())
        super().__init__(*args, **kwargs)

    def clean(self, data: Any, initial: Any = None) -> list[Any]:
        single_clean = super().clean
        if not data:
            return []
        if isinstance(data, (list, tuple)):
            return [single_clean(item, initial) for item in data if item]
        return [single_clean(data, initial)]


class DocumentCreateAdminForm(forms.ModelForm):
    topic = forms.ModelChoiceField(
        queryset=Topic.objects.select_related("tenant").filter(is_active=True).order_by("tenant__name", "name"),
        help_text="Select the target Topic (tenant is automatically inferred from the Topic).",
    )
    upload_file = forms.FileField(
        required=False,
        label="File to upload",
        help_text="Required when Source type is 'File Upload'. Uploaded to local temp storage (or S3 if enabled).",
    )
    source_url = forms.URLField(
        required=False,
        assume_scheme="https",
        label="Web URL",
        help_text="Required when Source type is 'Web URL'.",
    )
    title = forms.CharField(
        required=False,
        max_length=255,
        label="Title",
        help_text="Required when Source type is 'Manual Text'.",
    )
    manual_text = forms.CharField(
        required=False,
        label="Manual Text Content",
        widget=forms.Textarea(attrs={"rows": 12, "style": "width: 90%;"}),
        help_text="Required when Source type is 'Manual Text'. Markdown is supported.",
    )
    attachments = MultipleFileField(
        required=False,
        label="Attachments (optional)",
        help_text="Attach one or more files when Source type is 'Manual Text'. Each attachment is ingested as a separate child document.",
    )
    force_reindex = forms.BooleanField(
        required=False,
        initial=False,
        help_text="Re-ingest even if an indexed document with the same content hash already exists in this Topic.",
    )
    run_sync = forms.BooleanField(
        required=False,
        initial=False,
        label="Run immediately (sync)",
        help_text="Execute parse -> validate -> index synchronously in this request for debugging without a Celery worker.",
    )

    class Meta:
        model = Document
        fields = ["topic", "source_type"]

    def clean(self) -> dict[str, Any]:
        cleaned = super().clean() or {}
        topic: Topic | None = cleaned.get("topic")
        source_type = cleaned.get("source_type")
        upload_file = cleaned.get("upload_file")
        source_url = (cleaned.get("source_url") or "").strip()
        title = (cleaned.get("title") or "").strip()
        manual_text = (cleaned.get("manual_text") or "").strip()
        attachments = cleaned.get("attachments") or []
        force_reindex = bool(cleaned.get("force_reindex"))

        if source_type == Document.SourceType.FILE:
            if not upload_file:
                self.add_error("upload_file", "Please select a file to upload.")
                return cleaned
            raw_bytes = upload_file.read()
            upload_file.seek(0)
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            cleaned["_raw_bytes"] = raw_bytes
            cleaned["_source_uri"] = upload_file.name or "upload.bin"
            cleaned["_content_hash"] = content_hash
        elif source_type == Document.SourceType.URL:
            if not source_url:
                self.add_error("source_url", "Please enter a valid HTTP/HTTPS URL.")
                return cleaned
            content_hash = hashlib.sha256(source_url.encode("utf-8")).hexdigest()
            cleaned["_raw_bytes"] = source_url.encode("utf-8")
            cleaned["_source_uri"] = source_url
            cleaned["_content_hash"] = content_hash
        elif source_type == Document.SourceType.TEXT:
            if not title:
                self.add_error("title", "Please enter a title for the manual text submission.")
            if not manual_text:
                self.add_error("manual_text", "Please enter the text content to ingest.")
            if not title or not manual_text:
                return cleaned
            formatted = format_manual_text_markdown(title, manual_text)
            raw_bytes = formatted.encode("utf-8")
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            cleaned["_raw_bytes"] = raw_bytes
            cleaned["_source_uri"] = title
            cleaned["_content_hash"] = content_hash
            attachment_payloads: list[tuple[str, bytes]] = []
            for att in attachments:
                att_bytes = att.read()
                att.seek(0)
                attachment_payloads.append((att.name or "attachment.bin", att_bytes))
            cleaned["_attachments"] = attachment_payloads

        if topic and "_content_hash" in cleaned and not force_reindex:
            existing = (
                Document.objects.for_tenant(topic.tenant)
                .filter(
                    topic=topic,
                    content_hash=cleaned["_content_hash"],
                    status=Document.Status.INDEXED,
                )
                .first()
            )
            if existing:
                raise forms.ValidationError(
                    f"An indexed document with identical content already exists in this topic "
                    f"(Document ID: {existing.id}). Check 'Force reindex' to ingest again."
                )

        return cleaned

    def save(self, commit: bool = True) -> Document:
        doc: Document = super().save(commit=False)
        topic: Topic = self.cleaned_data["topic"]
        source_type: str = self.cleaned_data["source_type"]
        raw_bytes: bytes = self.cleaned_data["_raw_bytes"]
        source_uri: str = self.cleaned_data["_source_uri"]
        content_hash: str = self.cleaned_data["_content_hash"]

        doc_id = uuid.uuid4()
        if source_type == Document.SourceType.FILE:
            raw_key = f"tenants/{topic.tenant_id}/topics/{topic.id}/documents/{doc_id}/raw/{source_uri}"
        elif source_type == Document.SourceType.TEXT:
            raw_key = f"tenants/{topic.tenant_id}/topics/{topic.id}/documents/{doc_id}/raw/submission.md"
        else:
            raw_key = f"tenants/{topic.tenant_id}/topics/{topic.id}/documents/{doc_id}/raw/url.txt"

        saved_key = save_bytes(raw_key, raw_bytes)

        doc.id = doc_id
        doc.tenant = topic.tenant
        doc.topic = topic
        doc.source_type = source_type
        doc.source_uri = source_uri
        doc.raw_storage_key = saved_key
        doc.content_hash = content_hash
        doc.status = Document.Status.PENDING
        doc.schema_version_applied = topic.schema_version
        if commit:
            doc.save()
        return doc


class ChildDocumentInline(admin.TabularInline):
    model = Document
    fk_name = "parent_document"
    verbose_name = "Child Attachment Document"
    verbose_name_plural = "Child Attachment Documents"
    extra = 0
    can_delete = False
    max_num = 0
    fields = ("source_uri", "source_type", "status", "semantic_score", "created_at")
    readonly_fields = ("source_uri", "source_type", "status", "semantic_score", "created_at")
    show_change_link = True
    ordering = ("created_at",)


class DocumentChunkInline(admin.TabularInline):
    model = DocumentChunk
    extra = 0
    can_delete = False
    max_num = 0
    fields = ("chunk_index", "token_count", "content_preview", "metadata", "created_at")
    readonly_fields = ("chunk_index", "token_count", "content_preview", "metadata", "created_at")
    ordering = ("chunk_index",)

    @admin.display(description="Content")
    def content_preview(self, obj: DocumentChunk) -> str:
        text = obj.content or ""
        return text[:160] + ("…" if len(text) > 160 else "")


class DocumentCommentInline(admin.TabularInline):
    model = DocumentComment
    extra = 1
    fields = ("author", "content", "status", "created_at")
    readonly_fields = ("status", "created_at")
    ordering = ("created_at",)


class DocumentHistoryRecordInline(admin.TabularInline):
    model = DocumentHistoryRecord
    extra = 1
    fields = ("record_type", "event_date", "title", "content", "actor", "status", "semantic_score")
    readonly_fields = ("record_type", "status", "semantic_score")
    ordering = ("-event_date", "-created_at")


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    class Media:
        js = ("ingestion/js/document_source_toggle.js",)

    list_display = (
        "short_id",
        "tenant",
        "topic",
        "source_type",
        "source_uri_short",
        "parent_short",
        "status_badge",
        "semantic_score",
        "chunk_count",
        "created_at",
    )
    list_filter = ("status", "source_type", "tenant", "topic")
    search_fields = ("id", "source_uri", "content_hash", "topic__name", "tenant__name")
    readonly_fields = (
        "id",
        "tenant",
        "topic",
        "parent_document",
        "source_type",
        "source_uri",
        "raw_storage_key",
        "normalized_storage_key",
        "content_hash",
        "status",
        "schema_version_applied",
        "semantic_score",
        "extracted_metadata",
        "validation_report",
        "created_at",
        "updated_at",
    )
    actions = ["reindex_selected", "retry_selected"]

    def get_queryset(self, request: HttpRequest) -> QuerySet[Document]:
        return (
            super()
            .get_queryset(request)
            .select_related("tenant", "topic", "parent_document")
            .annotate(_chunk_count=Count("chunks"))
        )

    def get_readonly_fields(self, request: HttpRequest, obj: Document | None = None) -> tuple[str, ...]:
        if obj is None:
            return ()
        return self.readonly_fields

    def get_form(self, request: HttpRequest, obj: Document | None = None, **kwargs: Any) -> Any:
        if obj is None:
            kwargs["form"] = DocumentCreateAdminForm
        return super().get_form(request, obj, **kwargs)

    def get_fieldsets(self, request: HttpRequest, obj: Document | None = None) -> list[tuple[str | None, dict[str, Any]]]:
        if obj is None:
            return [
                (
                    "Target & Source Type",
                    {
                        "fields": (
                            "topic",
                            "source_type",
                        )
                    },
                ),
                (
                    "File Upload / Web URL",
                    {
                        "fields": (
                            "upload_file",
                            "source_url",
                        )
                    },
                ),
                (
                    "Manual Text Submission & Attachments",
                    {
                        "fields": (
                            "title",
                            "manual_text",
                            "attachments",
                        )
                    },
                ),
                (
                    "Execution Options",
                    {
                        "fields": (
                            "force_reindex",
                            "run_sync",
                        )
                    },
                ),
            ]
        return [
            (
                "Document Overview",
                {
                    "fields": (
                        "id",
                        "tenant",
                        "topic",
                        "parent_document",
                        "source_type",
                        "source_uri",
                        "status",
                        "semantic_score",
                        "schema_version_applied",
                    )
                },
            ),
            (
                "Extracted Metadata & Validation",
                {
                    "fields": (
                        "extracted_metadata",
                        "validation_report",
                    )
                },
            ),
            (
                "Storage & Timestamps",
                {
                    "classes": ("collapse",),
                    "fields": (
                        "content_hash",
                        "raw_storage_key",
                        "normalized_storage_key",
                        "created_at",
                        "updated_at",
                    ),
                },
            ),
        ]

    def get_inlines(self, request: HttpRequest, obj: Document | None = None) -> list[type[admin.TabularInline]]:
        if obj is None:
            return []
        return [DocumentCommentInline, DocumentHistoryRecordInline, ChildDocumentInline, DocumentChunkInline]

    def save_formset(self, request: HttpRequest, form: forms.ModelForm, formset: Any, change: bool) -> None:
        parent_doc: Document = form.instance
        instances = formset.save(commit=False)
        for deleted_obj in formset.deleted_objects:
            deleted_obj.delete()

        for obj in instances:
            if isinstance(obj, DocumentComment):
                obj.tenant = parent_doc.tenant
                obj.topic = parent_doc.topic
                obj.document = parent_doc
                obj.status = DocumentComment.Status.PENDING
                obj.save()
                dispatch_comment_index(str(obj.id))
            elif isinstance(obj, DocumentHistoryRecord):
                obj.tenant = parent_doc.tenant
                obj.topic = parent_doc.topic
                obj.document = parent_doc
                if not obj.event_date:
                    obj.event_date = timezone.now()
                obj.status = DocumentHistoryRecord.Status.PENDING
                obj.save()
                dispatch_history_pipeline(str(obj.id))
            else:
                obj.save()
        formset.save_m2m()

    def save_model(self, request: HttpRequest, obj: Document, form: forms.ModelForm, change: bool) -> None:
        super().save_model(request, obj, form, change)
        if not change:
            run_sync = bool(form.cleaned_data.get("run_sync"))
            force_reindex = bool(form.cleaned_data.get("force_reindex"))
            attachment_payloads: list[tuple[str, bytes]] = form.cleaned_data.get("_attachments") or []

            child_docs: list[Document] = []
            for att_filename, att_bytes in attachment_payloads:
                child_res = create_file_document(
                    tenant=obj.tenant,
                    topic=obj.topic,
                    filename=att_filename,
                    raw_bytes=att_bytes,
                    force_reindex=force_reindex,
                    parent_document=obj,
                )
                if not child_res.deduplicated:
                    child_docs.append(child_res.document)

            if run_sync:
                try:
                    run_ingestion_pipeline_sync(str(obj.id))
                    obj.refresh_from_db()
                    for child in child_docs:
                        run_ingestion_pipeline_sync(str(child.id))
                    extra = f" (+ {len(child_docs)} child attachment(s))" if child_docs else ""
                    self.message_user(
                        request,
                        f"Synchronous ingestion completed for {obj.id}{extra} — parent status: {obj.status}.",
                        level=messages.SUCCESS if obj.status == Document.Status.INDEXED else messages.WARNING,
                    )
                except Exception as exc:
                    self.message_user(
                        request,
                        f"Synchronous ingestion failed for {obj.id}: {exc}",
                        level=messages.ERROR,
                    )
            else:
                dispatch_ingestion_pipeline(str(obj.id))
                for child in child_docs:
                    dispatch_ingestion_pipeline(str(child.id))
                extra = f" and {len(child_docs)} child attachment(s)" if child_docs else ""
                self.message_user(
                    request,
                    f"Queued ingestion pipeline for {obj.id}{extra} on Celery queues (parsing -> llm_io -> indexing).",
                    level=messages.INFO,
                )

    def delete_model(self, request: HttpRequest, obj: Document) -> None:
        keys = collect_document_storage_keys(obj)
        super().delete_model(request, obj)
        for key in keys:
            delete_key(key)

    def delete_queryset(self, request: HttpRequest, queryset: QuerySet[Document]) -> None:
        keys: list[str] = []
        for doc in queryset.prefetch_related("child_documents"):
            keys.extend(collect_document_storage_keys(doc))
        super().delete_queryset(request, queryset)
        for key in keys:
            delete_key(key)

    @admin.display(description="ID")
    def short_id(self, obj: Document) -> str:
        return str(obj.id)[:8]

    @admin.display(description="Parent")
    def parent_short(self, obj: Document) -> str:
        return str(obj.parent_document_id)[:8] if obj.parent_document_id else "—"

    @admin.display(description="Source")
    def source_uri_short(self, obj: Document) -> str:
        uri = obj.source_uri or ""
        return uri[:60] + ("…" if len(uri) > 60 else "")

    @admin.display(description="Status")
    def status_badge(self, obj: Document) -> str:
        color = STATUS_COLORS.get(obj.status, "#6c757d")
        return format_html(
            '<span style="background:{};color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">{}</span>',
            color,
            obj.status,
        )

    @admin.display(description="Chunks", ordering="_chunk_count")
    def chunk_count(self, obj: Document) -> int:
        return int(getattr(obj, "_chunk_count", 0))

    @admin.action(description="Re-index selected documents (Celery)")
    def reindex_selected(self, request: HttpRequest, queryset: QuerySet[Document]) -> None:
        dispatched = 0
        for doc in queryset:
            if doc.normalized_storage_key:
                dispatch_index_only(str(doc.id))
                dispatched += 1
            elif doc.raw_storage_key or doc.source_type == Document.SourceType.URL:
                dispatch_ingestion_pipeline(str(doc.id))
                dispatched += 1
        self.message_user(request, f"Dispatched re-indexing for {dispatched} document(s).", level=messages.INFO)

    @admin.action(description="Retry full ingestion pipeline for selected documents (Celery)")
    def retry_selected(self, request: HttpRequest, queryset: QuerySet[Document]) -> None:
        count = 0
        for doc in queryset:
            doc.status = Document.Status.PENDING
            doc.save(update_fields=["status", "updated_at"])
            dispatch_ingestion_pipeline(str(doc.id))
            count += 1
        self.message_user(request, f"Queued full ingestion retry for {count} document(s).", level=messages.INFO)


@admin.register(DocumentComment)
class DocumentCommentAdmin(admin.ModelAdmin):
    list_display = (
        "short_id",
        "document",
        "tenant",
        "topic",
        "author",
        "status_badge",
        "content_preview",
        "created_at",
    )
    list_filter = ("status", "tenant", "topic")
    search_fields = ("id", "author", "content", "document__source_uri", "document__id")
    readonly_fields = ("id", "tenant", "topic", "status", "validation_report", "created_at", "updated_at")
    fields = (
        "id",
        "document",
        "tenant",
        "topic",
        "author",
        "content",
        "metadata",
        "status",
        "validation_report",
        "created_at",
        "updated_at",
    )
    actions = ["reindex_comments_async", "reindex_comments_sync"]

    def get_queryset(self, request: HttpRequest) -> QuerySet[DocumentComment]:
        return super().get_queryset(request).select_related("tenant", "topic", "document")

    def save_model(self, request: HttpRequest, obj: DocumentComment, form: forms.ModelForm, change: bool) -> None:
        obj.tenant = obj.document.tenant
        obj.topic = obj.document.topic
        obj.status = DocumentComment.Status.PENDING
        super().save_model(request, obj, form, change)
        dispatch_comment_index(str(obj.id))
        self.message_user(request, f"Queued indexing for comment {obj.id}.", level=messages.INFO)

    @admin.display(description="ID")
    def short_id(self, obj: DocumentComment) -> str:
        return str(obj.id)[:8]

    @admin.display(description="Status")
    def status_badge(self, obj: DocumentComment) -> str:
        color = STATUS_COLORS.get(obj.status, "#6c757d")
        return format_html(
            '<span style="background:{};color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">{}</span>',
            color,
            obj.status,
        )

    @admin.display(description="Content")
    def content_preview(self, obj: DocumentComment) -> str:
        text = obj.content or ""
        return text[:100] + ("…" if len(text) > 100 else "")

    @admin.action(description="Re-index selected comments (Celery)")
    def reindex_comments_async(self, request: HttpRequest, queryset: QuerySet[DocumentComment]) -> None:
        count = 0
        for comment in queryset:
            comment.status = DocumentComment.Status.PENDING
            comment.save(update_fields=["status", "updated_at"])
            dispatch_comment_index(str(comment.id))
            count += 1
        self.message_user(request, f"Queued re-indexing for {count} comment(s).", level=messages.INFO)

    @admin.action(description="Re-index selected comments (sync)")
    def reindex_comments_sync(self, request: HttpRequest, queryset: QuerySet[DocumentComment]) -> None:
        count = 0
        for comment in queryset:
            run_comment_index_sync(str(comment.id))
            count += 1
        self.message_user(request, f"Synchronously re-indexed {count} comment(s).", level=messages.SUCCESS)


@admin.register(DocumentHistoryRecord)
class DocumentHistoryRecordAdmin(admin.ModelAdmin):
    list_display = (
        "short_id",
        "document",
        "tenant",
        "topic",
        "record_type",
        "event_date",
        "title_short",
        "status_badge",
        "semantic_score",
        "created_at",
    )
    list_filter = ("status", "record_type", "tenant", "topic")
    search_fields = ("id", "title", "content", "actor", "document__source_uri", "document__id")
    readonly_fields = (
        "id",
        "tenant",
        "topic",
        "status",
        "semantic_score",
        "validation_report",
        "created_at",
        "updated_at",
    )
    fields = (
        "id",
        "document",
        "tenant",
        "topic",
        "record_type",
        "event_date",
        "title",
        "content",
        "actor",
        "snapshot",
        "status",
        "semantic_score",
        "validation_report",
        "created_at",
        "updated_at",
    )
    actions = [
        "revalidate_and_index_async",
        "revalidate_and_index_sync",
        "approve_quarantined_records",
        "reject_quarantined_records",
    ]

    def get_queryset(self, request: HttpRequest) -> QuerySet[DocumentHistoryRecord]:
        return super().get_queryset(request).select_related("tenant", "topic", "document")

    def save_model(
        self, request: HttpRequest, obj: DocumentHistoryRecord, form: forms.ModelForm, change: bool
    ) -> None:
        obj.tenant = obj.document.tenant
        obj.topic = obj.document.topic
        if not obj.event_date:
            obj.event_date = timezone.now()
        obj.status = DocumentHistoryRecord.Status.PENDING
        super().save_model(request, obj, form, change)
        dispatch_history_pipeline(str(obj.id))
        self.message_user(
            request, f"Queued semantic validation and indexing for history record {obj.id}.", level=messages.INFO
        )

    @admin.display(description="ID")
    def short_id(self, obj: DocumentHistoryRecord) -> str:
        return str(obj.id)[:8]

    @admin.display(description="Title")
    def title_short(self, obj: DocumentHistoryRecord) -> str:
        title = obj.title or ""
        return title[:60] + ("…" if len(title) > 60 else "")

    @admin.display(description="Status")
    def status_badge(self, obj: DocumentHistoryRecord) -> str:
        color = STATUS_COLORS.get(obj.status, "#6c757d")
        return format_html(
            '<span style="background:{};color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">{}</span>',
            color,
            obj.status,
        )

    @admin.action(description="Re-run semantic check & index (Celery)")
    def revalidate_and_index_async(
        self, request: HttpRequest, queryset: QuerySet[DocumentHistoryRecord]
    ) -> None:
        count = 0
        for rec in queryset:
            rec.status = DocumentHistoryRecord.Status.PENDING
            rec.save(update_fields=["status", "updated_at"])
            dispatch_history_pipeline(str(rec.id))
            count += 1
        self.message_user(request, f"Queued semantic check & indexing for {count} history record(s).", level=messages.INFO)

    @admin.action(description="Re-run semantic check & index (sync)")
    def revalidate_and_index_sync(
        self, request: HttpRequest, queryset: QuerySet[DocumentHistoryRecord]
    ) -> None:
        count = 0
        for rec in queryset:
            run_history_pipeline_sync(str(rec.id))
            count += 1
        self.message_user(request, f"Synchronously processed {count} history record(s).", level=messages.SUCCESS)

    @admin.action(description="Approve override & index quarantined records")
    def approve_quarantined_records(
        self, request: HttpRequest, queryset: QuerySet[DocumentHistoryRecord]
    ) -> None:
        count = 0
        for rec in queryset.filter(status=DocumentHistoryRecord.Status.QUARANTINED):
            approve_quarantined_history_record(rec)
            count += 1
        self.message_user(request, f"Approved override & queued indexing for {count} record(s).", level=messages.INFO)

    @admin.action(description="Reject quarantined records")
    def reject_quarantined_records(
        self, request: HttpRequest, queryset: QuerySet[DocumentHistoryRecord]
    ) -> None:
        count = 0
        for rec in queryset.filter(status=DocumentHistoryRecord.Status.QUARANTINED):
            reject_quarantined_history_record(rec)
            count += 1
        self.message_user(request, f"Rejected {count} quarantined history record(s).", level=messages.WARNING)


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = (
        "document",
        "chunk_type",
        "tenant",
        "topic",
        "chunk_index",
        "token_count",
        "content_preview",
        "created_at",
    )
    list_filter = ("chunk_type", "tenant", "topic")
    search_fields = ("content", "document__source_uri", "document__id")
    readonly_fields = (
        "id",
        "tenant",
        "topic",
        "document",
        "chunk_type",
        "comment",
        "history_record",
        "chunk_index",
        "token_count",
        "content",
        "metadata",
        "created_at",
    )
    exclude = ("embedding", "search_vector")

    def has_add_permission(self, request: HttpRequest) -> bool:
        return False

    def has_change_permission(self, request: HttpRequest, obj: DocumentChunk | None = None) -> bool:
        return False

    @admin.display(description="Content")
    def content_preview(self, obj: DocumentChunk) -> str:
        text = obj.content or ""
        return text[:120] + ("…" if len(text) > 120 else "")
