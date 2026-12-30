"""Script that contains the Pydantic Models for the Rest API Response."""

from enum import Enum

from pydantic import BaseModel, Field


class Status(str, Enum):
    """Status."""

    SUCCESS = "success"
    FAILURE = "failure"


class SearchResponse(BaseModel):
    """The request parameters for explaining the output."""

    text: str = Field(..., title="Text", description="The text of the document.")
    page: int = Field(..., title="Page", description="The page of the document.")
    source: str = Field(..., title="Source", description="The source of the document.")


class EmbeddingResponse(BaseModel):
    """The Response for the Embedding endpoint."""

    status: Status = Field(Status.SUCCESS, title="Status", description="The status of the request.")
    files: list[str] = Field([], title="Files", description="The list of files that were embedded.")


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
