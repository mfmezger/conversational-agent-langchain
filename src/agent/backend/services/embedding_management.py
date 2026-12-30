"""LiteLLM Backend."""

from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFium2Loader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from agent.data_model.response_data_model import Outcome
from agent.utils.config import config
from agent.utils.embeddings import get_embedding_model
from agent.utils.vdb import delete_points, find_points_by_source, generate_collection, init_vdb

load_dotenv()


class DocumentExistsError(Exception):
    """The collection already holds documents with these names, and replacing them was not requested."""


class OldVersionRemainsError(Exception):
    """The new version is stored, but the old one could not be removed."""


class EmbeddingManagement:
    """Wrapper for cohere llms."""

    def __init__(self, collection_name: str | None) -> None:
        """Init the Litellm Service."""
        self.cfg = config

        if collection_name:
            self.collection_name = collection_name

        embedding = get_embedding_model(self.cfg)

        self.vector_db = init_vdb(collection_name=self.collection_name, embedding=embedding)

    def embed_documents(self, directory: str, file_ending: str = ".pdf", *, replace: bool = False) -> dict[str, Outcome]:
        """Embeds the documents in the given directory.

        With `replace`, older versions are removed, but only after the new ones are stored. If embedding fails, the old
        versions stay searchable and what was stored of the new ones is removed again.

        Args:
        ----
            directory (str): PDF Directory.
            file_ending (str): File ending of the documents.
            replace (bool): Replace documents of the same name. Everyone who may upload can then remove the content of others.

        Returns:
        -------
            dict[str, Outcome]: What happened to each document, by file name.

        Raises:
        ------
            DocumentExistsError: If a document exists and `replace` is not set. Nothing is changed then.
            OldVersionRemainsError: If the new versions are stored but the old ones could not be removed.

        """
        # Match the ending in any case, so that REPORT.PDF is loaded too.
        pattern = "*" + "".join(f"[{char.lower()}{char.upper()}]" if char.isalpha() else char for char in file_ending)
        # TODO: refactor to use markdownit
        if file_ending == ".pdf":
            loader = DirectoryLoader(directory, glob=pattern, loader_cls=PyPDFium2Loader)
        elif file_ending == ".txt":
            loader = DirectoryLoader(directory, glob=pattern, loader_cls=TextLoader)
        else:
            msg = "File ending not supported."
            raise ValueError(msg)

        splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=200, length_function=len, separators=["\n\n", "\n", ".", "!"], add_start_index=True)

        names = sorted(path.name for path in Path(directory).glob(pattern))
        old_points = find_points_by_source(self.collection_name, sources=names) if names else {}
        if old_points and not replace:
            msg = f"Already in the collection: {', '.join(sorted(old_points))}"
            raise DocumentExistsError(msg)

        docs = [doc for doc in loader.load_and_split(splitter) if doc.page_content.strip()]

        logger.info(f"Loaded {len(docs)} documents.")
        sources = {Path(doc.metadata["source"]).name for doc in docs}
        outcomes = {
            name: (Outcome.REPLACED if name in old_points else Outcome.ADDED)
            if name in sources
            else (Outcome.KEPT_OLD_VERSION if name in old_points else Outcome.NO_TEXT)
            for name in names
        }
        if not docs:
            logger.warning(f"No text found in the {file_ending} files. Nothing was changed.")
            return outcomes

        text_list = [doc.page_content for doc in docs]
        metadata_list = [doc.metadata for doc in docs]

        for m in metadata_list:
            m["source"] = Path(m["source"]).name

        new_points = [str(uuid4()) for _ in docs]
        try:
            self.vector_db.add_texts(texts=text_list, metadatas=metadata_list, ids=new_points)
        except Exception:
            self._discard(new_points)
            raise

        outdated = [point for name in sorted(sources) for point in old_points.get(name, [])]
        if outdated:
            try:
                delete_points(self.collection_name, ids=outdated)
            except Exception as e:
                # Keep the new points: the old ones may be gone although the request failed.
                msg = "The new version is stored, but the old one could not be removed."
                raise OldVersionRemainsError(msg) from e
            logger.info(f"Removed {len(outdated)} outdated points.")

        logger.info("SUCCESS: Texts embedded.")
        return outcomes

    def _discard(self, points: list[str]) -> None:
        """Remove what a failed upload stored. If that fails too, the next replacement removes it."""
        try:
            delete_points(self.collection_name, ids=points)
        except Exception:
            logger.warning(f"Could not remove a partial upload from collection '{self.collection_name}'.")

    def create_collection(self, name: str) -> bool:
        """Create a new collection in the Vector Database."""
        generate_collection(name, self.cfg.embedding_size)
        return True


if __name__ == "__main__":
    query = "Was ist Attention?"

    cohere_service = EmbeddingManagement(collection_name="")

    cohere_service.embed_documents(directory="tests/resources/")
