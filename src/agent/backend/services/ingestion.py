"""The shared path of all uploads into the vector database."""

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from agent.backend.services.embedding_management import EmbeddingManagement
from agent.data_model.response_data_model import Outcome


class InvalidFileNameError(ValueError):
    """The name of an upload cannot identify it."""


def validate_file_name(name: str) -> None:
    """Accept only plain file names, so that an upload cannot be written outside its folder.

    Names with a leading dot are rejected too: the document loader skips hidden files, so their text would be lost.
    The name is rejected instead of changed because it identifies the document later, for example when deleting it.
    """
    if not name or name.startswith(".") or any(char in name for char in "/\\\0"):
        msg = f"Invalid file name: {name!r}"
        raise InvalidFileNameError(msg)


def ingest_files(files: Sequence[tuple[str, bytes]], collection_name: str, file_ending: str, *, replace: bool = False) -> dict[str, Outcome]:
    """Write the files to a temporary folder, embed them and remove the folder again.

    This blocks. Call it in a thread from async code.

    Args:
    ----
        files (Sequence[tuple[str, bytes]]): Name and content of each file.
        collection_name (str): Name of the Qdrant Collection.
        file_ending (str): File ending of the documents.
        replace (bool): Replace documents that are already in the collection.

    Returns:
    -------
        dict[str, Outcome]: What happened to each file, by name.

    Raises:
    ------
        InvalidFileNameError: If a name is not a plain file name, has another ending or is used twice. Nothing is written
            or embedded then.
        DocumentExistsError: If a document exists and `replace` is not set. Nothing is changed then.
        OldVersionRemainsError: If the new versions are stored but the old ones could not be removed.

    """
    file_ending = file_ending.lower()
    if file_ending not in {".pdf", ".txt"}:
        msg = f"Unsupported file ending: {file_ending!r}."
        raise InvalidFileNameError(msg)
    for name, _ in files:
        validate_file_name(name)
        if not name.lower().endswith(file_ending):
            msg = f"{name!r} does not end with {file_ending!r}."
            raise InvalidFileNameError(msg)
    if len({name for name, _ in files}) < len(files):
        msg = "Two files have the same name."
        raise InvalidFileNameError(msg)

    service = EmbeddingManagement(collection_name=collection_name)
    directory = tempfile.mkdtemp(prefix="ingestion_")
    try:
        for name, content in files:
            # Distinct names can refer to the same file on a case-insensitive filesystem.
            try:
                with (Path(directory) / name).open("xb") as target:
                    target.write(content)
            except FileExistsError as e:
                msg = f"File name {name!r} conflicts with another upload."
                raise InvalidFileNameError(msg) from e
        return service.embed_documents(directory=directory, file_ending=file_ending, replace=replace)
    finally:
        _remove(directory)


def _remove(directory: str) -> None:
    """Remove the folder. A failure is only logged: the documents are stored by now, or their own error matters more."""
    try:
        shutil.rmtree(directory)
    except OSError:
        logger.exception(f"Could not remove the uploaded files in {directory}")
