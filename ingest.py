"""Paso 2: carga los documentos, los divide en chunks y los sube a Pinecone.

Lee:  los archivos .md de data/fastapi/ y las keys del archivo .env
Deja: un vector por chunk en Pinecone (namespace fastapi-docs), con el texto en la metadata
Tambien lo usa rag_system.py, que reutiliza load_documents() y split_documents() para BM25.

    python ingest.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_DIR = Path(__file__).parent / "data" / "fastapi"
NAMESPACE = "fastapi-docs"
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 600  # tokens: dentro del rango recomendado de 500 a 800
CHUNK_OVERLAP = 80  # tokens que se repiten entre un chunk y el siguiente
BATCH_SIZE = 100  # vectores por lote: dentro del rango recomendado de 100 a 200


def check_env_vars(names: list[str]) -> None:
    """Corta con un mensaje claro si falta alguna variable en el .env."""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise SystemExit(
            f"Faltan variables de entorno: {', '.join(missing)}. "
            "Crea un archivo .env en la raiz del proyecto (ver README)."
        )


def load_documents() -> list[Document]:
    """Lee cada archivo .md y le agrega metadatos: fuente, id del documento y categoria."""
    documents = []
    for path in sorted(DATA_DIR.rglob("*.md")):
        doc_id = path.relative_to(DATA_DIR).with_suffix("").as_posix()  # ej: tutorial/cors
        documents.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={
                    "doc_id": doc_id,
                    "source": f"https://fastapi.tiangolo.com/{doc_id}/",
                    "category": doc_id.split("/")[0],  # tutorial, advanced o deployment
                },
            )
        )
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Divide cada documento en chunks de CHUNK_SIZE tokens y les agrega "page" (parte N)."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for document in documents:
        for number, chunk in enumerate(splitter.split_documents([document]), start=1):
            chunk.metadata["page"] = number  # parte N del documento
            chunks.append(chunk)
    return chunks


if __name__ == "__main__":
    check_env_vars(["PINECONE_API_KEY", "OPENAI_API_KEY", "INDEX_NAME"])
    documents = load_documents()
    chunks = split_documents(documents)
    print(f"{len(documents)} documentos -> {len(chunks)} chunks")

    # PineconeVectorStore guarda el texto original en la metadata (campo "text")
    vector_store = PineconeVectorStore(
        index_name=os.environ["INDEX_NAME"],
        embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        namespace=NAMESPACE,
    )

    # Ids fijos: si se vuelve a correr, se sobrescriben en lugar de duplicarse
    ids = [f"{c.metadata['doc_id']}#{c.metadata['page']}" for c in chunks]

    # Subida por lotes de 100 vectores
    for start in range(0, len(chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        vector_store.add_documents(chunks[start:end], ids=ids[start:end])
        print(f"Subidos {min(end, len(chunks))}/{len(chunks)}")

    print(f"Listo: namespace '{NAMESPACE}' en el indice '{os.environ['INDEX_NAME']}'.")
