"""Recuperador hibrido: BM25 (busqueda lexica) + Pinecone (busqueda semantica).

Lee:  el namespace fastapi-docs de Pinecone y los mismos chunks locales para BM25
Deja: imprime los 5 documentos mas relevantes para una pregunta
Lo usa evaluate.py, y tambien se puede correr a mano:

    python rag_system.py "¿Como uso CORSMiddleware?"
    python rag_system.py "¿Como configuro HTTPS?" --category deployment
"""

import argparse
import os
import re
import sys

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from ingest import EMBEDDING_MODEL, NAMESPACE, check_env_vars, load_documents, split_documents

# Mismo peso para la busqueda lexica y la semantica
BM25_WEIGHT = 0.5
VECTOR_WEIGHT = 0.5

# Valores posibles del campo "category" en la metadata (las carpetas de data/fastapi/)
CATEGORIES = ("tutorial", "advanced", "deployment")


def tokenize(text: str) -> list[str]:
    """Pasa a minusculas y separa en palabras, ignorando signos como ` * ? ( ).
    Sin esto, BM25 separa solo por espacios y "`CORSMiddleware`" no coincide con "CORSMiddleware"."""
    return re.findall(r"\w+", text.lower())


def validate_category(category: str | None) -> str | None:
    """Acepta None (sin filtro) o una de CATEGORIES; si no, corta con un error claro."""
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Categoria '{category}' invalida. Opciones: {', '.join(CATEGORIES)}.")
    return category


def build_bm25(chunks, k: int, category: str | None = None) -> BM25Retriever:
    """BM25 sobre los chunks; con category, solo sobre los chunks de esa seccion."""
    if category is not None:
        chunks = [c for c in chunks if c.metadata["category"] == category]
    return BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokenize)


def vector_search_kwargs(k: int, category: str | None = None) -> dict:
    """Parametros de busqueda en Pinecone; con category, filtra por la metadata."""
    kwargs = {"k": k}
    if category is not None:
        kwargs["filter"] = {"category": {"$eq": category}}
    return kwargs


class RAGSystem:
    """Recibe una pregunta y devuelve los k documentos mas relevantes,
    combinando BM25 y Pinecone con un EnsembleRetriever.
    Opcionalmente filtra por la seccion de la documentacion (category)."""

    def __init__(self, k: int = 5):
        check_env_vars(["PINECONE_API_KEY", "OPENAI_API_KEY", "INDEX_NAME"])
        self.k = k

        # Recuperador semantico: busca por significado en Pinecone
        self.vector_store = PineconeVectorStore(
            index_name=os.environ["INDEX_NAME"],
            embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
            namespace=NAMESPACE,
        )
        # Recuperador lexico: BM25 usa los mismos chunks que se subieron a Pinecone
        self.chunks = split_documents(load_documents())

        self._retrievers = {}  # un EnsembleRetriever por categoria, armado la primera vez que se pide
        self.retriever = self.retriever_for(None)

    def retriever_for(self, category: str | None) -> EnsembleRetriever:
        """EnsembleRetriever (BM25 + Pinecone) restringido a una categoria, o sin filtro si es None."""
        category = validate_category(category)
        if category not in self._retrievers:
            bm25_retriever = build_bm25(self.chunks, self.k, category)
            vector_retriever = self.vector_store.as_retriever(
                search_kwargs=vector_search_kwargs(self.k, category)
            )
            # Combina ambos rankings con RRF (Reciprocal Rank Fusion)
            self._retrievers[category] = EnsembleRetriever(
                retrievers=[bm25_retriever, vector_retriever],
                weights=[BM25_WEIGHT, VECTOR_WEIGHT],
            )
        return self._retrievers[category]

    def search(self, query: str, category: str | None = None):
        """Devuelve los top-k documentos; con category, solo de esa seccion."""
        return self.retriever_for(category).invoke(query)[: self.k]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # para que la consola de Windows muestre acentos
    parser = argparse.ArgumentParser(description="Busca en la documentacion de FastAPI.")
    parser.add_argument("query", nargs="?", default="¿Cómo uso CORSMiddleware para permitir otros dominios?")
    parser.add_argument("--category", choices=CATEGORIES, help="filtra por seccion de la documentacion")
    args = parser.parse_args()

    rag = RAGSystem()
    for i, doc in enumerate(rag.search(args.query, category=args.category), start=1):
        meta = doc.metadata
        print(f"{i}. [{meta['category']}] {meta['doc_id']} (parte {int(meta['page'])}) - {meta['source']}")
