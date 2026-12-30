"""Vector Database Utilities."""

import warnings

from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from loguru import logger
from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.http.models.models import UpdateResult

from agent.utils.config import Config

_SPARSE_VECTOR_NAME = "fast-sparse-bm25"
_sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
_vector_store_cache: dict[str, QdrantVectorStore] = {}

SCROLL_PAGE_SIZE = 1000

settings = Config()

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, message="Api key is used with an insecure connection")
    _qdrant_client = QdrantClient(
        location=settings.qdrant_url,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, message="Api key is used with an insecure connection")
    _async_qdrant_client = AsyncQdrantClient(
        location=settings.qdrant_url,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )


def init_vdb(collection_name: str, embedding: Embeddings) -> QdrantVectorStore:
    """Establish a connection to the Qdrant DB.

    Args:
    ----
        collection_name (str): name of the collection in the Qdrant DB.
        embedding (Embeddings): Embedding Type.

    Returns:
    -------
        Qdrant: Established Connection to the Vector DB including Embeddings.

    """
    logger.info(f"USING COLLECTION: {collection_name}")

    vector_db = QdrantVectorStore(
        client=load_vec_db_conn(),
        collection_name=collection_name,
        embedding=embedding,
        sparse_embedding=_sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        sparse_vector_name=_SPARSE_VECTOR_NAME,
    )
    logger.info("SUCCESS: Qdrant DB initialized.")

    return vector_db


def load_vec_db_conn() -> QdrantClient:
    """Return the module-level synchronous QdrantClient singleton.

    Returns
    -------
        QdrantClient: The shared QdrantClient instance.

    """
    return _qdrant_client


def get_async_qdrant_client() -> AsyncQdrantClient:
    """Return the module-level asynchronous QdrantClient singleton.

    Returns
    -------
        AsyncQdrantClient: The shared AsyncQdrantClient instance.

    """
    return _async_qdrant_client


def get_vector_store(collection_name: str, embedding: Embeddings) -> QdrantVectorStore:
    """Return a cached hybrid vector store for a collection."""
    if collection_name not in _vector_store_cache:
        _vector_store_cache[collection_name] = init_vdb(collection_name=collection_name, embedding=embedding)
    return _vector_store_cache[collection_name]


def initialize_vector_db(collection_name: str, embeddings_size: int) -> None:
    """Initializes the vector db for a given backend.

    Args:
    ----
        collection_name (str): Name of the Collection
        embeddings_size (int): Size of the Embeddings

    """
    client = load_vec_db_conn()
    if client.collection_exists(collection_name=collection_name):
        logger.info(f"SUCCESS: Collection {collection_name} already exists.")
    else:
        generate_collection(collection_name=collection_name, embeddings_size=embeddings_size)


def _sparse_vectors_config() -> dict[str, models.SparseVectorParams]:
    """Return the BM25 sparse vector config, which needs the IDF modifier."""
    return {
        _SPARSE_VECTOR_NAME: models.SparseVectorParams(
            index=models.SparseIndexParams(),
            modifier=models.Modifier.IDF,
        )
    }


def generate_collection(collection_name: str, embeddings_size: int) -> None:
    """Generate a collection for a given backend.

    Args:
    ----
        collection_name (str): Name of the Collection
        embeddings_size (int): Size of the Embeddings

    """
    client = load_vec_db_conn()
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=embeddings_size, distance=models.Distance.COSINE),
        sparse_vectors_config=_sparse_vectors_config(),
    )
    logger.info(f"SUCCESS: Collection {collection_name} created.")


def find_points_by_source(collection_name: str, sources: list[str]) -> dict[str, list[models.ExtendedPointId]]:
    """Return the ids of all points that belong to one of the sources. Sources without points are left out."""
    client = load_vec_db_conn()
    source_filter = models.Filter(must=[models.FieldCondition(key="metadata.source", match=models.MatchAny(any=sources))])
    ids: dict[str, list[models.ExtendedPointId]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=source_filter,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=["metadata.source"],
            with_vectors=False,
        )
        for point in points:
            ids.setdefault((point.payload or {})["metadata"]["source"], []).append(point.id)
        if offset is None:
            return ids


def delete_points(collection_name: str, ids: list[models.ExtendedPointId]) -> None:
    """Delete points by id."""
    load_vec_db_conn().delete(collection_name=collection_name, points_selector=models.PointIdsList(points=ids))


async def delete_documents_by_source(collection_name: str, source: str) -> UpdateResult:
    """Delete all documents with a matching source from a collection."""
    client = get_async_qdrant_client()
    return await client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source)),
                ],
            )
        ),
    )


async def initialize_vector_db_async(collection_name: str, embeddings_size: int) -> None:
    """Initializes the vector db for a given backend asynchronously.

    Args:
    ----
        collection_name (str): Name of the Collection
        embeddings_size (int): Size of the Embeddings

    """
    client = get_async_qdrant_client()
    if await client.collection_exists(collection_name=collection_name):
        logger.info(f"SUCCESS: Collection {collection_name} already exists.")
    else:
        await generate_collection_async(collection_name=collection_name, embeddings_size=embeddings_size)


async def generate_collection_async(collection_name: str, embeddings_size: int) -> None:
    """Generate a collection for a given backend asynchronously.

    Args:
    ----
        collection_name (str): Name of the Collection
        embeddings_size (int): Size of the Embeddings

    """
    client = get_async_qdrant_client()
    await client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=embeddings_size, distance=models.Distance.COSINE),
        sparse_vectors_config=_sparse_vectors_config(),
    )
    logger.info(f"SUCCESS: Collection {collection_name} created.")


def initialize_all_vector_dbs(config: Config) -> None:
    """Initializes all vector dbs."""
    initialize_vector_db(collection_name=config.qdrant_collection_name, embeddings_size=config.embedding_size)
