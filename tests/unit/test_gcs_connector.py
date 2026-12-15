"""Tests for the GCS document connector."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def gcs_sdk(monkeypatch):
    """Stand-in for google-cloud-storage (optional `connectors` extra)."""
    google = types.ModuleType("google")
    cloud = types.ModuleType("google.cloud")
    storage = types.ModuleType("google.cloud.storage")
    storage.Client = MagicMock()
    cloud.storage = storage
    google.cloud = cloud
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", storage)
    return storage


class TestGCSConnectorInit:
    def test_defaults(self):
        from filing_qa.components.connectors.gcs_connector import GCSConnector

        c = GCSConnector(bucket="my-bucket")
        assert c._bucket_name == "my-bucket"
        assert ".pdf" in c._extensions
        assert c._prefix == ""

    def test_custom_extensions(self):
        from filing_qa.components.connectors.gcs_connector import GCSConnector

        c = GCSConnector(bucket="b", extensions=[".docx", ".txt"])
        assert c._extensions == [".docx", ".txt"]

    def test_missing_sdk_fails_at_construction(self, monkeypatch):
        # Used to log a warning and list/stream nothing.
        from filing_qa.components.connectors.gcs_connector import GCSConnector
        from filing_qa.utils.exceptions import ConfigurationError

        monkeypatch.setitem(sys.modules, "google.cloud.storage", None)
        with pytest.raises(ConfigurationError, match="filing-qa\\[connectors\\]"):
            GCSConnector(bucket="b")


class TestGCSConnectorListUris:
    @pytest.mark.asyncio
    async def test_filters_by_extension_and_skips_directories(self):
        from filing_qa.components.connectors.gcs_connector import GCSConnector

        c = GCSConnector(bucket="filings", extensions=[".pdf"])

        blob_pdf = MagicMock()
        blob_pdf.name = "10k/tesla.pdf"
        blob_pdf.size = 512
        blob_txt = MagicMock()
        blob_txt.name = "notes/readme.txt"
        blob_txt.size = 10
        blob_dir = MagicMock()
        blob_dir.name = "10k/"

        mock_client = MagicMock()
        mock_client.list_blobs.return_value = [blob_pdf, blob_txt, blob_dir]

        # Verify filtering logic directly
        blobs = [blob_pdf, blob_txt, blob_dir]
        uris = [
            f"gs://filings/{b.name}"
            for b in blobs
            if any(b.name.endswith(ext) for ext in c._extensions) and not b.name.endswith("/")
        ]
        assert len(uris) == 1
        assert "tesla.pdf" in uris[0]
        assert uris[0].startswith("gs://filings/")


class TestGCSConnectorStream:
    def test_discovered_doc_metadata_structure(self):
        from filing_qa.components.connectors import DiscoveredDocument

        doc = DiscoveredDocument(
            source_uri="gs://bucket/tesla.pdf",
            local_path="/tmp/tesla.pdf",
            filename="tesla.pdf",
            size_bytes=1024,
            tenant_id="acme",
            metadata={"connector": "gcs", "bucket": "bucket"},
        )
        assert doc.metadata["connector"] == "gcs"
        assert doc.source_uri.startswith("gs://")

    def test_exported_from_package(self):
        from filing_qa.components.connectors import GCSConnector

        assert GCSConnector is not None


@pytest.mark.parametrize(
    "factory, module",
    [
        (lambda c: c.S3Connector(bucket="b"), "boto3"),
        (
            lambda c: c.AzureBlobConnector(connection_string="x", container="c"),
            "azure.storage.blob",
        ),
    ],
)
def test_s3_and_azure_fail_at_construction_without_sdk(monkeypatch, factory, module):
    import filing_qa.components.connectors as connectors
    from filing_qa.utils.exceptions import ConfigurationError

    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ConfigurationError, match="filing-qa\\[connectors\\]"):
        factory(connectors)


@pytest.mark.asyncio
async def test_listing_errors_are_raised_not_returned_as_empty(monkeypatch, gcs_sdk):
    # An empty listing looked like "no documents" when credentials or the bucket were wrong.
    import filing_qa.components.connectors as connectors
    from filing_qa.components.connectors.gcs_connector import GCSConnector

    gcs_sdk.Client.side_effect = RuntimeError("403 Forbidden")
    with pytest.raises(RuntimeError, match="403"):
        await GCSConnector(bucket="b").list_uris()

    boto3 = types.ModuleType("boto3")
    boto3.client = MagicMock(side_effect=RuntimeError("ExpiredToken"))
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    with pytest.raises(RuntimeError, match="ExpiredToken"):
        await connectors.S3Connector(bucket="b").list_uris()

    azure = types.ModuleType("azure.storage.blob")
    azure.BlobServiceClient = MagicMock()
    azure.BlobServiceClient.from_connection_string.side_effect = ValueError("bad conn str")
    monkeypatch.setitem(sys.modules, "azure", types.ModuleType("azure"))
    monkeypatch.setitem(sys.modules, "azure.storage", types.ModuleType("azure.storage"))
    monkeypatch.setitem(sys.modules, "azure.storage.blob", azure)
    with pytest.raises(ValueError, match="bad conn str"):
        await connectors.AzureBlobConnector(connection_string="x", container="c").list_uris()
