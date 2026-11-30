"""Recuperador hibrido: BM25 (busqueda lexica) + Pinecone (busqueda semantica).

Lee:  el namespace fastapi-docs de Pinecone y los mismos chunks locales para BM25
Deja: imprime los 5 documentos mas relevantes para una pregunta
Lo usa evaluate.py, y tambien se puede correr a mano:

    python rag_system.py "¿Como uso CORSMiddleware?"
"""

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


def tokenize(text: str) -> list[str]:
    """Pasa a minusculas y separa en palabras, ignorando signos como ` * ? ( ).
    Sin esto, BM25 separa solo por espacios y "`CORSMiddleware`" no coincide con "CORSMiddleware"."""
    return re.findall(r"\w+", text.lower())


class RAGSystem:
    """Recibe una pregunta y devuelve los k documentos mas relevantes,
    combinando BM25 y Pinecone con un EnsembleRetriever."""

    def __init__(self, k: int = 5):
        check_env_vars(["PINECONE_API_KEY", "OPENAI_API_KEY", "INDEX_NAME"])
        self.k = k

        # 1. Recuperador semantico: busca por significado en Pinecone
        vector_store = PineconeVectorStore(
            index_name=os.environ["INDEX_NAME"],
            embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
            namespace=NAMESPACE,
        )
        vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})

        # 2. Recuperador lexico: BM25 busca coincidencias exactas de palabras
        #    (sirve para nombres tecnicos como CORSMiddleware o PyJWT)
        chunks = split_documents(load_documents())
        bm25_retriever = BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokenize)

        # 3. EnsembleRetriever combina ambos rankings con RRF (Reciprocal Rank Fusion)
        self.retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[BM25_WEIGHT, VECTOR_WEIGHT],
        )

    def search(self, query: str):
        """Devuelve los top-k documentos combinando resultados lexicos y semanticos."""
        return self.retriever.invoke(query)[: self.k]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # para que la consola de Windows muestre acentos
    query = sys.argv[1] if len(sys.argv) > 1 else "¿Cómo uso CORSMiddleware para permitir otros dominios?"
    rag = RAGSystem()
    for i, doc in enumerate(rag.search(query), start=1):
        print(f"{i}. {doc.metadata['doc_id']} (parte {int(doc.metadata['page'])}) - {doc.metadata['source']}")
