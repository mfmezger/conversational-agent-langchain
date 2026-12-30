"""Routes to manage embeddings."""

import asyncio
from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from agent.backend.services.embedding_management import DocumentExistsError, OldVersionRemainsError
from agent.backend.services.ingestion import InvalidFileNameError, ingest_files
from agent.data_model.request_data_model import EmbeddTextRequest
from agent.data_model.response_data_model import EmbeddingResponse, Outcome

router = APIRouter()


async def _ingest(files: Sequence[tuple[str, bytes]], collection_name: str, file_ending: str, *, replace: bool) -> dict[str, Outcome]:
    """Ingest the files without blocking the event loop and translate failures to HTTP errors."""
    try:
        return await asyncio.to_thread(ingest_files, files, collection_name=collection_name, file_ending=file_ending, replace=replace)
    except InvalidFileNameError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except DocumentExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"{e}. Set replace=true to replace the old version.") from e
    except OldVersionRemainsError as e:
        logger.exception(f"Outdated points remain in collection '{collection_name}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{e} Upload again with replace=true to remove it.",
        ) from e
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
    *,
    replace: bool = False,
) -> EmbeddingResponse:
    """Embed the uploaded documents.

    - **collection_name**: The target collection for the document embeddings.
    - **files**: A list of uploaded files. The names must not contain a path or start with a dot.
    - **file_ending**: The file extension all documents must have, in upper or lower case.
    - **replace**: Replace documents of the same name. Without it, the request fails with 409 if one exists.

    `outcomes` in the response says for each file whether it was added, replaced an old version or had no text.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were uploaded.",
        )

    logger.info(f"Starting embedding process for {len(files)} documents.")
    uploads = [(file.filename or "", await file.read()) for file in files]
    outcomes = await _ingest(uploads, collection_name=collection_name, file_ending=file_ending, replace=replace)
    return EmbeddingResponse(status="success", files=[name for name, _ in uploads], outcomes=outcomes)


@router.post("/string/", tags=["embeddings"])
async def embedd_text(embedding: EmbeddTextRequest, collection_name: str, *, replace: bool = False) -> EmbeddingResponse:
    """Embed a text. If one with the same name exists, the request fails with 409 unless **replace** is set."""
    logger.info("Embedding Text")
    upload = (f"{embedding.file_name}.txt", embedding.text.encode())
    outcomes = await _ingest([upload], collection_name=collection_name, file_ending=".txt", replace=replace)
    return EmbeddingResponse(status="success", files=[embedding.file_name], outcomes={embedding.file_name: outcomes[upload[0]]})
