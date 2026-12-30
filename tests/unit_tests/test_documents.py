from __future__ import annotations

import asyncio
import itertools
import json
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document

from agent.backend.services.documents import _merge_chunks
from agent.backend.services.splitting import document_splitter
from agent.utils.vdb import scroll_payloads


def _point(source: str, text: str = "", **metadata: object) -> SimpleNamespace:
    return SimpleNamespace(payload={"page_content": text, "metadata": {"source": source, **metadata}})


@pytest.fixture
def qdrant():
    client = AsyncMock()
    client.collection_exists.return_value = True
    with (
        patch("agent.utils.vdb.get_async_qdrant_client", return_value=client),
        patch("agent.routes.collection.get_async_qdrant_client", return_value=client),
    ):
        yield client


@pytest.mark.parametrize(
    ("text", "overlaps"),
    [
        ("\n\n".join(f"Absatz {i}. " + "Ein Satz über Wildblumen. " * 12 for i in range(9)).strip(), False),
        ("\n\n".join(f"Absatz {i} über Wildblumen auf dem Dach." for i in range(80)), True),
        # A paragraph that repeats the end of the previous chunk
        ("Anfang " + "a" * 693 + "Dieser Satz steht zweimal auf der Seite." + "\n\nDieser Satz steht zweimal auf der Seite.", False),
        ("Anfang " + "a" * 693 + "Dieser Satz steht zweimal auf der Seite." + "\n\nDieser Satz steht zweimal auf der Seite.\n\n" + "b" * 700, False),
        ("Anfang " + "a" * 760 + "\n\n".join(["Dieser Satz steht dreimal auf der Seite."] * 3) + "\n\n" + "b" * 760, False),
        ("a" * 737 + " Wolke.\nWolke.\nWolke.\n\n", False),
        ("\n\n".join(["Immer derselbe Absatz."] * 120), True),
    ],
)
def test_merge_chunks_restores_the_split_text(text: str, overlaps: bool) -> None:
    chunks = [(doc.metadata["start_index"], doc.page_content) for doc in document_splitter().create_documents([text])]
    assert len(chunks) > 1
    assert any(start + len(chunk) > following for (start, chunk), (following, _) in itertools.pairwise(chunks)) == overlaps

    merged = _merge_chunks(chunks[::-1])

    assert merged.split() == text.split()
    assert all(chunk in merged for _, chunk in chunks)


def test_merge_chunks_restores_random_repetitive_texts() -> None:
    for seed in range(300):
        rng = random.Random(seed)  # noqa: S311
        paragraphs = ["".join(rng.choice("ab .!") for _ in range(rng.choice([1, 20, 90, 300, 760]))) for _ in range(2)]
        # Repeated paragraphs next to ones that are too long for a chunk are the hard case.
        paragraphs += ["Dieser Satz steht mehrmals auf der Seite.", "a" * 760]
        text = "".join(rng.choice(paragraphs) + rng.choice(["\n", "\n\n", "\n\n\n\n", " "]) for _ in range(rng.randint(2, 30)))
        chunks = [(doc.metadata["start_index"], doc.page_content) for doc in document_splitter().create_documents([text])]

        assert all(text.startswith(chunk, start) for start, chunk in chunks), seed
        assert _merge_chunks(chunks).split() == text.split(), seed


def test_merge_chunks_keeps_chunks_without_start_index() -> None:
    assert _merge_chunks([(None, "b"), (None, "a"), (None, "b")]) == "b\n\na"


def test_list_documents_counts_chunks_across_scroll_pages(qdrant, client) -> None:
    qdrant.scroll.side_effect = [([_point("b.pdf"), _point("a.txt")], "next"), ([_point("b.pdf")], None)]

    response = client.get("/collection/papers/documents")

    assert response.json() == [{"source": "a.txt", "chunks": 1}, {"source": "b.pdf", "chunks": 2}]
    assert qdrant.scroll.await_args_list[1].kwargs["offset"] == "next"


def test_document_content_is_ordered_by_page_and_position(qdrant, client) -> None:
    qdrant.scroll.return_value = (
        [_point("a.pdf", "zwei", page=1, start_index=0), _point("a.pdf", "bcd", page=0, start_index=1), _point("a.pdf", "ab", page=0, start_index=0)],
        None,
    )

    response = client.get("/collection/papers/documents/content", params={"source": "a.pdf"})

    assert response.json() == {"source": "a.pdf", "pages": [{"page": 0, "text": "abcd"}, {"page": 1, "text": "zwei"}]}
    assert qdrant.scroll.await_args.kwargs["scroll_filter"].must[0].match.value == "a.pdf"


def test_empty_source_never_reads_the_whole_collection(qdrant, client) -> None:
    assert client.get("/collection/papers/documents/content", params={"source": ""}).status_code == 422
    qdrant.scroll.assert_not_awaited()


def test_scroll_payloads_filters_by_an_empty_source(qdrant) -> None:
    qdrant.scroll.return_value = ([], None)

    async def read() -> list[dict]:
        return [payload async for payload in scroll_payloads("papers", source="")]

    assert asyncio.run(read()) == []
    assert qdrant.scroll.await_args.kwargs["scroll_filter"] is not None


def test_missing_collection_and_document_return_404(qdrant, client) -> None:
    qdrant.scroll.return_value = ([], None)
    assert client.get("/collection/papers/documents/content", params={"source": "x.pdf"}).status_code == 404

    qdrant.collection_exists.return_value = False
    assert client.get("/collection/papers/documents").status_code == 404


def test_list_collections(qdrant, client) -> None:
    qdrant.get_collections.return_value = SimpleNamespace(collections=[SimpleNamespace(name="b"), SimpleNamespace(name="a")])
    assert client.get("/collection/").json() == ["a", "b"]


def test_stream_sends_citations_before_the_answer(client) -> None:
    docs = [Document(page_content="Beleg", metadata={"source": "a.pdf", "page": 0})]

    async def events(*_args: object, **_kwargs: object):
        yield {"event": "on_chain_end", "name": "reranker", "data": {"output": {"documents": docs}}, "metadata": {}}
        yield {
            "event": "on_chat_model_stream",
            "name": "llm",
            "data": {"chunk": SimpleNamespace(content="Ja [0].")},
            "metadata": {"langgraph_node": "response_synthesizer"},
        }
        yield {"event": "on_chain_end", "name": "LangGraph", "data": {"output": {"documents": docs}}, "metadata": {}}

    with patch("agent.routes.rag.graph") as graph:
        graph.with_config.return_value.astream_events = events
        response = client.post("/rag/stream", json={"messages": [{"role": "user", "content": "?"}], "collection_name": "papers"})

    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [line["type"] for line in lines] == ["status", "citation", "content", "citation", "status"]
    assert lines[1]["data"] == [{"document": ["Beleg"], "metadata": [{"source": "a.pdf", "page": 0}]}]
