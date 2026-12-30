"""Script that contains the Pydantic Models for the Rest API Response."""

from enum import Enum, StrEnum

from pydantic import BaseModel, Field


class Status(str, Enum):
    """Status."""

    SUCCESS = "success"
    FAILURE = "failure"


class SearchResponse(BaseModel):
    """The request parameters for explaining the output."""

    text: str = Field(..., title="Text", description="The text of the document.")
    page: int | None = Field(None, title="Page", description="The page of the document. Text files have none.")
    source: str = Field(..., title="Source", description="The source of the document.")


class Outcome(StrEnum):
    """What an upload did to a document."""

    ADDED = "added"
    REPLACED = "replaced"
    KEPT_OLD_VERSION = "kept_old_version"
    """The new file has no text, so the old version is still searchable."""
    NO_TEXT = "no_text"
    """The file has no text and there is no old version."""


class EmbeddingResponse(BaseModel):
    """The Response for the Embedding endpoint."""

    status: Status = Field(Status.SUCCESS, title="Status", description="The status of the request.")
    files: list[str] = Field([], title="Files", description="The files that were uploaded.")
    outcomes: dict[str, Outcome] = Field({}, title="Outcomes", description="What the upload did to each file.")


class DocumentSummary(BaseModel):
    """A document in a collection."""

    source: str = Field(..., title="Source", description="The file name of the document.")
    chunks: int = Field(..., title="Chunks", description="The number of stored chunks.")


class DocumentPage(BaseModel):
    """The text of one page."""

    page: int | None = Field(None, title="Page", description="The page, starting at 0. Documents without pages have none.")
    text: str = Field(..., title="Text", description="The text of the page.")


class DocumentContent(BaseModel):
    """The stored text of a document."""

    source: str = Field(..., title="Source", description="The file name of the document.")
    pages: list[DocumentPage] = Field(..., title="Pages", description="The pages that contain text, in order.")


class QAResponse(BaseModel):
    """The Response for the QA endpoint."""

    answer: str = Field(..., title="Answer", description="The answer to the question.")
    meta_data: list


class ExplainQAResponse(BaseModel):
    """The Response for the Explain QA endpoint."""

    answer: str = Field(..., title="Answer", description="The answer to the question.")
    meta_data: list
    explanation: str = Field(..., title="Explanation", description="The explanation for the answer.")
    text: str = Field(..., title="Text", description="The text of the document.")
    score: float = Field(..., title="Score", description="The score of the document.")
