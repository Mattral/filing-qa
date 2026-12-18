"""Document registry: IDs from file contents, records per (tenant, document ID)."""

import json

import pytest

from filing_qa.components.version_manager import DocumentVersionManager, file_document_id


@pytest.fixture
def registry(tmp_path):
    return DocumentVersionManager(registry_path=str(tmp_path / "documents.json"))


def _file(tmp_path, name, content: bytes):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_document_id_depends_on_contents_not_name_or_place(tmp_path):
    a = _file(tmp_path, "report.pdf", b"%PDF same bytes")
    (tmp_path / "other").mkdir()
    b = _file(tmp_path / "other", "renamed.pdf", b"%PDF same bytes")
    assert file_document_id(a) == file_document_id(b)
    assert len(file_document_id(a)) == 32


def test_a_change_after_the_first_4kb_is_a_different_document(tmp_path):
    head = b"%PDF" + b"x" * 5000
    a = _file(tmp_path, "a.pdf", head + b"Q3 revenue 23,350")
    b = _file(tmp_path, "b.pdf", head + b"Q3 revenue 23,999")
    assert file_document_id(a) != file_document_id(b)


def test_register_then_indexed(registry):
    record = registry.register("doc1", "report.pdf", "acme", page_count=12)
    assert record.status == "indexed" and record.filename == "report.pdf"
    assert registry.is_indexed("doc1", "acme")
    assert not registry.is_indexed("doc1", "globex")
    assert not registry.is_indexed("doc2", "acme")


def test_a_deleted_document_is_not_indexed_and_can_be_registered_again(registry):
    registry.register("doc1", "report.pdf", "acme")
    registry.set_status("doc1", "acme", "deleted")
    assert not registry.is_indexed("doc1", "acme")
    registry.register("doc1", "report.pdf", "acme")
    assert registry.is_indexed("doc1", "acme")


def test_set_status_records_failed_steps(registry):
    registry.register("doc1", "report.pdf", "acme")
    record = registry.set_status("doc1", "acme", "deletion_incomplete", ["bm25"])
    assert record.status == "deletion_incomplete" and record.failed_steps == ["bm25"]
    with pytest.raises(KeyError):
        registry.set_status("missing", "acme", "deleted")


def test_records_are_per_tenant_and_persist(tmp_path):
    path = str(tmp_path / "documents.json")
    first = DocumentVersionManager(registry_path=path)
    first.register("doc1", "report.pdf", "acme", page_count=3)
    first.register("doc2", "other.pdf", "acme")
    first.register("doc1", "report.pdf", "globex")

    again = DocumentVersionManager(registry_path=path)
    assert [d.document_id for d in again.get_all_docs("acme")] == ["doc1", "doc2"]
    assert again.get("doc1", "acme").page_count == 3
    assert [d.tenant_id for d in again.get_all_docs("globex")] == ["globex"]


def test_entries_from_the_old_registry_format_are_kept_but_ignored(tmp_path):
    path = tmp_path / "documents.json"
    legacy = {"acme:abc123": [{"doc_id": "abc123", "version": 1}]}
    path.write_text(json.dumps(legacy))

    registry = DocumentVersionManager(registry_path=str(path))
    assert registry.get_all_docs("acme") == []
    registry.register("doc1", "report.pdf", "acme")

    assert json.loads(path.read_text())["acme:abc123"] == legacy["acme:abc123"]


def test_a_corrupt_registry_is_an_error_not_an_empty_one(tmp_path):
    path = tmp_path / "documents.json"
    path.write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        DocumentVersionManager(registry_path=str(path))


def test_default_registry_path_comes_from_config(tmp_path, monkeypatch):
    from filing_qa.config import reset_config

    path = tmp_path / "reg" / "versions.json"
    monkeypatch.setenv("DOC_REGISTRY_PATH", str(path))
    reset_config()
    DocumentVersionManager().register("doc1", "a.pdf", "default")
    assert path.exists()
    reset_config()
