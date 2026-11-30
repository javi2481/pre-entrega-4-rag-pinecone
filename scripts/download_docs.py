"""Descarga 25 paginas de la documentacion de FastAPI (licencia MIT) en data/fastapi/.

Los archivos ya estan incluidos en el repo, para que el golden set siempre coincida con
los documentos. Solo hace falta correrlo si se quiere volver a bajar el dataset.
"""

from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs"
DATA_DIR = Path(__file__).parent.parent / "data" / "fastapi"

PAGINAS = [
    "tutorial/first-steps",
    "tutorial/path-params",
    "tutorial/query-params",
    "tutorial/body",
    "tutorial/response-model",
    "tutorial/handling-errors",
    "tutorial/dependencies/index",
    "tutorial/dependencies/dependencies-with-yield",
    "tutorial/security/oauth2-jwt",
    "tutorial/middleware",
    "tutorial/cors",
    "tutorial/sql-databases",
    "tutorial/background-tasks",
    "tutorial/bigger-applications",
    "tutorial/static-files",
    "tutorial/testing",
    "tutorial/request-files",
    "advanced/events",
    "advanced/websockets",
    "advanced/settings",
    "advanced/custom-response",
    "advanced/security/http-basic-auth",
    "deployment/docker",
    "deployment/https",
    "deployment/server-workers",
]

for pagina in PAGINAS:
    destino = DATA_DIR / f"{pagina}.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{BASE_URL}/{pagina}.md") as respuesta:
        destino.write_bytes(respuesta.read())
    print(f"Descargado: {pagina}")

print(f"{len(PAGINAS)} paginas guardadas en {DATA_DIR}")
