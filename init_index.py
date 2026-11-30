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

check_env_vars(["PINECONE_API_KEY", "INDEX_NAME"])
INDEX_NAME = os.environ["INDEX_NAME"]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

if pc.has_index(INDEX_NAME):
    print(f"El indice '{INDEX_NAME}' ya existe.")
else:
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric=METRIC,
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )
    print(f"Indice '{INDEX_NAME}' creado.")

# Evita el error de "mismatch de dimensiones"
info = pc.describe_index(INDEX_NAME)
if info.dimension != DIMENSION:
    raise SystemExit(
        f"Error: el indice '{INDEX_NAME}' tiene dimension {info.dimension} y el modelo usa {DIMENSION}. "
        "Usa otro INDEX_NAME en el .env o borra el indice desde la consola de Pinecone."
    )

print(f"Dimension: {info.dimension} | Metrica: {info.metric}")
print(pc.Index(INDEX_NAME).describe_index_stats())
