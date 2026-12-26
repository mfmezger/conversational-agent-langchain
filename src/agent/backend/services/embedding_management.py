"""LiteLLM Backend."""

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFium2Loader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from agent.utils.config import config
from agent.utils.embeddings import get_embedding_model
from agent.utils.vdb import delete_points, find_points_by_source, generate_collection, init_vdb

load_dotenv()


class EmbeddingManagement:
    """Wrapper for cohere llms."""

    def __init__(self, collection_name: str | None) -> None:
        """Init the Litellm Service."""
        self.cfg = config

        if collection_name:
            self.collection_name = collection_name

        embedding = get_embedding_model(self.cfg)

        self.vector_db = init_vdb(collection_name=self.collection_name, embedding=embedding)

    def embed_documents(self, directory: str, file_ending: str = ".pdf") -> None:
        """Embeds the documents in the given directory and replaces older versions of them.

        The old points are removed only after the new ones are stored. If embedding fails, the old version stays
        searchable, and the next successful run removes whatever the failed one left behind.

        Args:
        ----
            directory (str): PDF Directory.
            file_ending (str): File ending of the documents.

        """
        # TODO: refactor to use markdownit
        if file_ending == ".pdf":
            loader = DirectoryLoader(directory, glob="*" + file_ending, loader_cls=PyPDFium2Loader)
        elif file_ending == ".txt":
            loader = DirectoryLoader(directory, glob="*" + file_ending, loader_cls=TextLoader)
        else:
            msg = "File ending not supported."
            raise ValueError(msg)

        splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=200, length_function=len, separators=["\n\n", "\n", ".", "!"])

        docs = loader.load_and_split(splitter)

        logger.info(f"Loaded {len(docs)} documents.")
        if not docs:
            logger.warning(f"No text found in the {file_ending} files. Nothing was changed.")
            return

        text_list = [doc.page_content for doc in docs]
        metadata_list = [doc.metadata for doc in docs]

        for m in metadata_list:
            m["source"] = Path(m["source"]).name

        outdated = find_points_by_source(self.collection_name, sources=sorted({m["source"] for m in metadata_list}))
        self.vector_db.add_texts(texts=text_list, metadatas=metadata_list)
        if outdated:
            delete_points(self.collection_name, ids=outdated)
            logger.info(f"Removed {len(outdated)} outdated points.")

        logger.info("SUCCESS: Texts embedded.")

    def create_collection(self, name: str) -> bool:
        """Create a new collection in the Vector Database."""
        generate_collection(name, self.cfg.embedding_size)
        return True


if __name__ == "__main__":
    query = "Was ist Attention?"

    cohere_service = EmbeddingManagement(collection_name="")

    cohere_service.embed_documents(directory="tests/resources/")
