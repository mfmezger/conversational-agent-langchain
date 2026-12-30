"""Routes for the collection management."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import JSONResponse

from agent.backend.services.documents import list_documents, read_document
from agent.data_model.response_data_model import DocumentContent, DocumentSummary
from agent.utils.vdb import get_async_qdrant_client, initialize_vector_db_async, list_collections

router = APIRouter()


async def _require_collection(collection_name: str) -> None:
    if not await get_async_qdrant_client().collection_exists(collection_name=collection_name):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Collection '{collection_name}' does not exist.")


@router.get(path="/", tags=["collection"])
async def get_collections() -> list[str]:
    """List the names of all collections."""
    return await list_collections()


@router.get(path="/{collection_name}/documents", tags=["collection"])
async def get_documents(collection_name: str) -> list[DocumentSummary]:
    """List the documents of a collection."""
    await _require_collection(collection_name)
    return await list_documents(collection_name)


@router.get(path="/{collection_name}/documents/content", tags=["collection"])
async def get_document_content(collection_name: str, source: Annotated[str, Query(min_length=1)]) -> DocumentContent:
    """Return the stored text of a document, page by page."""
    await _require_collection(collection_name)
    document = await read_document(collection_name, source)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{source}' does not exist.")
    return document


@router.post(path="/create/{collection_name}", tags=["collection"])
async def create_collection(collection_name: str, embeddings_size: Annotated[int, Query(gt=0, le=5000)]) -> JSONResponse:
    """Create a new collection.

    Args:
    ----
        collection_name (str): Name of the Qdrant Collection
        embeddings_size (int): The size of the embeddings.

    Returns:
    -------
        JSONResponse: Success Message.

    """
    await initialize_vector_db_async(collection_name=collection_name, embeddings_size=embeddings_size)
    return JSONResponse(content={"message": f"Collection {collection_name} created."})
