"""Uploads through the API into an in-memory Qdrant. Only the embedding model is replaced."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from agent.utils import vdb

COLLECTION = "docs"
SIZE = 8


@pytest.fixture
def upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The directory in which the temporary upload folders are created."""
    directory = tmp_path / "uploads"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


@pytest.fixture
def qdrant(monkeypatch: pytest.MonkeyPatch, upload_dir: Path) -> Iterator[QdrantClient]:
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=SIZE, distance=models.Distance.COSINE))
    monkeypatch.setattr(vdb, "_qdrant_client", client)

    def dense_store(collection_name: str, embedding: Embeddings) -> QdrantVectorStore:
        return QdrantVectorStore(client=client, collection_name=collection_name, embedding=embedding)

    module = "agent.backend.services.embedding_management"
    monkeypatch.setattr(f"{module}.init_vdb", dense_store)
    monkeypatch.setattr(f"{module}.get_embedding_model", lambda _: DeterministicFakeEmbedding(size=SIZE))
    yield client
    client.close()


@pytest.fixture
def stored(qdrant: QdrantClient) -> Callable[[], list[tuple[str, str]]]:
    """Source and text of everything in the collection."""

    def read() -> list[tuple[str, str]]:
        points, _ = qdrant.scroll(COLLECTION, limit=10_000)
        return sorted((p.payload["metadata"]["source"], p.payload["page_content"]) for p in points if p.payload)

    return read


def upload(client, *files: tuple[str, str]):
    return client.post(
        "/embeddings/documents",
        params={"collection_name": COLLECTION, "file_ending": ".txt"},
        files=[("files", (name, text.encode(), "text/plain")) for name, text in files],
    )


def embed_text(client, name: str, text: str):
    return client.post("/embeddings/string/", params={"collection_name": COLLECTION}, json={"text": text, "file_name": name})


def test_uploads_are_stored_and_leave_no_files(client, stored, upload_dir: Path) -> None:
    response = upload(client, ("a.txt", "first"), ("My Übersicht (1).txt", "second"))

    assert response.status_code == 200
    assert response.json() == {"status": "success", "files": ["a.txt", "My Übersicht (1).txt"]}
    assert stored() == [("My Übersicht (1).txt", "second"), ("a.txt", "first")]
    assert list(upload_dir.iterdir()) == []


def test_text_is_stored_under_its_name(client, stored, upload_dir: Path) -> None:
    response = embed_text(client, "文档", "hello")

    assert response.json() == {"status": "success", "files": ["文档"]}
    assert stored() == [("文档.txt", "hello")]
    assert list(upload_dir.iterdir()) == []


@pytest.mark.parametrize("name", ["../../escaped.txt", "/escaped.txt", "sub/escaped.txt", "..\\escaped.txt", ".."])
def test_a_name_with_a_path_is_rejected_before_anything_is_stored(client, stored, tmp_path: Path, name: str) -> None:
    response = upload(client, ("good.txt", "good"), (name, "bad"))

    assert response.status_code == 400
    assert "Invalid file name" in response.json()["detail"]
    assert stored() == []
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_a_text_name_with_a_path_is_rejected(client, stored) -> None:
    assert embed_text(client, "../escaped", "bad").status_code == 400
    assert stored() == []


def test_two_files_with_the_same_name_are_rejected(client, stored) -> None:
    assert upload(client, ("a.txt", "one"), ("a.txt", "two")).status_code == 400
    assert stored() == []


def test_uploading_again_replaces_only_that_document(client, stored, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vdb, "SCROLL_PAGE_SIZE", 2)
    long = "\n\n".join(f"{i} " + "x" * 700 for i in range(5))
    upload(client, ("a.txt", long), ("b.txt", "other"))
    assert len(stored()) > 5

    assert upload(client, ("a.txt", "new")).status_code == 200
    assert stored() == [("a.txt", "new"), ("b.txt", "other")]


def test_the_old_version_survives_a_failed_upload(client, stored, upload_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upload(client, ("a.txt", "old"))

    embed = DeterministicFakeEmbedding.embed_documents

    def fail(self: DeterministicFakeEmbedding, texts: list[str]) -> list[list[float]]:
        # The vector store embeds a dummy text when it connects. Fail later, when the document itself is embedded.
        if "new" in texts:
            raise RuntimeError("embedding provider is down")
        return embed(self, texts)

    with monkeypatch.context() as patched:
        patched.setattr(DeterministicFakeEmbedding, "embed_documents", fail)
        response = upload(client, ("a.txt", "new"))

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to embed the documents."
    assert stored() == [("a.txt", "old")]
    assert list(upload_dir.iterdir()) == []


def test_an_empty_file_does_not_remove_the_old_version(client, stored) -> None:
    upload(client, ("a.txt", "old"))
    assert upload(client, ("a.txt", "")).status_code == 200
    assert stored() == [("a.txt", "old")]
