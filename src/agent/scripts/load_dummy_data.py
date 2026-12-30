"""Simple Upload script for test data."""

from agent.backend.services.embedding_management import EmbeddingManagement

# from agent.utils.vdb import generate_collection


def main() -> None:
    """Generating test collection and uploading data for testing."""
    # generate_collection(collection_name="asdf", embeddings_size=1536)
    vdb = EmbeddingManagement(collection_name="default")
    vdb.embed_documents(directory="resources", replace=True)


if __name__ == "__main__":
    main()
