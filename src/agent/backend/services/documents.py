"""Read stored documents back from the vector database."""

from collections import Counter, defaultdict

from agent.data_model.response_data_model import DocumentContent, DocumentPage, DocumentSummary
from agent.utils.vdb import scroll_payloads


def _merge_chunks(chunks: list[tuple[int | None, str]]) -> str:
    """Rebuild a text from its overlapping chunks.

    Chunks stored before start indexes were recorded have no known order, so they are only listed below each other.
    """
    text = ""
    for start, chunk in sorted((start, chunk) for start, chunk in chunks if start is not None):
        if start > len(text):
            # The splitter strips whitespace between chunks.
            text = text.ljust(start - 1) + "\n"
        text += chunk[len(text) - start :]
    unordered = dict.fromkeys(chunk for start, chunk in chunks if start is None)
    return "\n\n".join(part for part in (text, *unordered) if part)


async def list_documents(collection_name: str) -> list[DocumentSummary]:
    """List the documents of a collection by name."""
    counts: Counter[str] = Counter()
    async for payload in scroll_payloads(collection_name, fields=["metadata.source"]):
        if source := payload.get("metadata", {}).get("source"):
            counts[source] += 1
    return [DocumentSummary(source=source, chunks=chunks) for source, chunks in sorted(counts.items())]


async def read_document(collection_name: str, source: str) -> DocumentContent | None:
    """Return the text of a document, or None if the collection does not contain it."""
    pages: defaultdict[int | None, list[tuple[int | None, str]]] = defaultdict(list)
    async for payload in scroll_payloads(collection_name, source=source):
        metadata = payload["metadata"]
        pages[metadata.get("page")].append((metadata.get("start_index"), payload["page_content"]))
    if not pages:
        return None
    ordered = sorted(pages.items(), key=lambda item: -1 if item[0] is None else item[0])
    return DocumentContent(source=source, pages=[DocumentPage(page=page, text=_merge_chunks(chunks)) for page, chunks in ordered])
