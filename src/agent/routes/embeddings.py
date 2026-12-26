"""Routes to manage embeddings."""

import asyncio
from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from agent.backend.services.ingestion import InvalidFileNameError, ingest_files
from agent.data_model.request_data_model import EmbeddTextRequest
from agent.data_model.response_data_model import EmbeddingResponse

router = APIRouter()


async def _ingest(files: Sequence[tuple[str, bytes]], collection_name: str, file_ending: str) -> None:
    """Ingest the files without blocking the event loop and translate failures to HTTP errors."""
    try:
        await asyncio.to_thread(ingest_files, files, collection_name=collection_name, file_ending=file_ending)
    except InvalidFileNameError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except Exception as e:
        logger.exception(f"Embedding failed for collection '{collection_name}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to embed the documents.",
        ) from e


@router.post(
    "/documents",
    tags=["embeddings"],
    summary="Embeds multiple documents from uploaded files.",
)
async def post_embed_documents(
    collection_name: str,
    files: Annotated[list[UploadFile], File(description="A list of files to be embedded.")],
    file_ending: str = ".pdf",
) -> EmbeddingResponse:
    """Embed the uploaded documents. A document that is already in the collection is replaced.

    - **collection_name**: The target collection for the document embeddings.
    - **files**: A list of uploaded files. The names must not contain a path.
    - **file_ending**: The expected file extension for filtering documents.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were uploaded.",
        )

    logger.info(f"Starting embedding process for {len(files)} documents.")
    uploads = [(file.filename or "", await file.read()) for file in files]
    await _ingest(uploads, collection_name=collection_name, file_ending=file_ending)
    return EmbeddingResponse(status="success", files=[name for name, _ in uploads])


@router.post("/string/", tags=["embeddings"])
async def embedd_text(embedding: EmbeddTextRequest, collection_name: str) -> EmbeddingResponse:
    """Embed a text. A text with the same name that is already in the collection is replaced."""
    logger.info("Embedding Text")
    upload = (f"{embedding.file_name}.txt", embedding.text.encode())
    await _ingest([upload], collection_name=collection_name, file_ending=".txt")
    return EmbeddingResponse(status="success", files=[embedding.file_name])
