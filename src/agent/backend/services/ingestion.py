"""The shared path of all uploads into the vector database."""

import tempfile
from collections.abc import Sequence
from pathlib import Path

from agent.backend.services.embedding_management import EmbeddingManagement


class InvalidFileNameError(ValueError):
    """The name of an upload cannot identify it."""


def validate_file_name(name: str) -> None:
    """Accept only plain file names, so that an upload cannot be written outside its folder.

    The name is rejected instead of changed because it identifies the document later, for example when deleting it.
    """
    if name in {"", ".", ".."} or any(char in name for char in "/\\\0"):
        msg = f"Invalid file name: {name!r}"
        raise InvalidFileNameError(msg)


def ingest_files(files: Sequence[tuple[str, bytes]], collection_name: str, file_ending: str) -> None:
    """Write the files to a temporary folder, embed them and remove the folder again.

    This blocks. Call it in a thread from async code.

    Args:
    ----
        files (Sequence[tuple[str, bytes]]): Name and content of each file.
        collection_name (str): Name of the Qdrant Collection.
        file_ending (str): File ending of the documents.

    Raises:
    ------
        InvalidFileNameError: If a name is not a plain file name or is used twice. Nothing is written or embedded then.

    """
    for name, _ in files:
        validate_file_name(name)
    if len({name for name, _ in files}) < len(files):
        msg = "Two files have the same name."
        raise InvalidFileNameError(msg)

    service = EmbeddingManagement(collection_name=collection_name)
    with tempfile.TemporaryDirectory(prefix="ingestion_") as directory:
        for name, content in files:
            (Path(directory) / name).write_bytes(content)
        service.embed_documents(directory=directory, file_ending=file_ending)
