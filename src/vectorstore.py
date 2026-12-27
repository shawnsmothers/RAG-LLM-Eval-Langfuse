
import threading

import chromadb
from chromadb.utils import embedding_functions

from src import config

_collection = None
_collection_lock = threading.Lock()


def get_collection():
    """Return the cached Chroma collection, initializing it thread-safely."""
    global _collection
    if _collection is not None:
        return _collection

    with _collection_lock:
        if _collection is not None:
            return _collection

        client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))

        embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.OPENAI_EMBEDDING_MODEL,
        )

        _collection = client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
        return _collection