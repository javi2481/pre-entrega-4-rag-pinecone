"""Paso 1: verifica si el indice existe en Pinecone y lo crea si hace falta (Serverless).

Lee:  PINECONE_API_KEY e INDEX_NAME del archivo .env
Deja: el indice creado en Pinecone (si no existia)

    python init_index.py
"""

import os

from pinecone import Pinecone, ServerlessSpec

from ingest import check_env_vars

DIMENSION = 1536  # tamaño de los vectores de text-embedding-3-small
METRIC = "cosine"  # la metrica para la que estan pensados los embeddings de OpenAI
CLOUD = "aws"
REGION = "us-east-1"  # region disponible en el plan gratuito de Pinecone


def init_index(pc: Pinecone, index_name: str):
    """Crea el indice Serverless si no existe y verifica que la dimension coincida.
    Devuelve la descripcion del indice. Corta con SystemExit si la dimension no coincide."""
    if pc.has_index(index_name):
        print(f"El indice '{index_name}' ya existe.")
    else:
        pc.create_index(
            name=index_name,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
        print(f"Indice '{index_name}' creado.")

    # Evita el error de "mismatch de dimensiones"
    info = pc.describe_index(index_name)
    if info.dimension != DIMENSION:
        raise SystemExit(
            f"Error: el indice '{index_name}' tiene dimension {info.dimension} y el modelo usa {DIMENSION}. "
            "Usa otro INDEX_NAME en el .env o borra el indice desde la consola de Pinecone."
        )
    return info


if __name__ == "__main__":
    check_env_vars(["PINECONE_API_KEY", "INDEX_NAME"])
    index_name = os.environ["INDEX_NAME"]
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    info = init_index(pc, index_name)
    print(f"Dimension: {info.dimension} | Metrica: {info.metric}")
    print(pc.Index(index_name).describe_index_stats())
