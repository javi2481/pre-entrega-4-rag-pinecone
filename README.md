# Sistema RAG escalable en la nube con Pinecone

**Un buscador sobre la documentación de FastAPI que combina búsqueda por palabras (BM25) y por significado (embeddings), guardado en Pinecone Serverless y evaluado con Recall@5 y Precision@5.**

En la [pre-entrega 3](https://github.com/javi2481/pre-entrega-3-rag-local) armamos un RAG local con ChromaDB. En esta llevamos la parte de recuperación a la nube: los documentos se parten en fragmentos, se convierten en vectores con OpenAI y se guardan en un índice de **Pinecone Serverless**. Para buscar usamos un **recuperador híbrido** que junta los resultados de BM25 y de Pinecone, y medimos qué tan bien encuentra el documento correcto con un set de 5 preguntas.

**La consigna, en una línea:** armar un módulo de recuperación en Python con ingesta a Pinecone Serverless usando metadatos, una clase `RAGSystem` con un `EnsembleRetriever` (BM25 + vectorial) y un `evaluate.py` que calcule Recall@5 y Precision@5 sobre un golden set.

| | |
|---|---|
| **Tipo** | Pre-entrega 4 |
| **Autor** | Rodolfo Javier Berrone |
| **Año** | 2026 |
| **Documentos** | 25 páginas de la documentación oficial de FastAPI (tutorial, avanzado y deployment) |
| **Resultado** | Recall@5 = 1.00 · Precision@5 = 0.84 |

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-EnsembleRetriever-1C3C3C)
![Pinecone](https://img.shields.io/badge/vector%20store-Pinecone%20Serverless-000000)
![BM25](https://img.shields.io/badge/léxico-BM25-6b7280)
![Embeddings](https://img.shields.io/badge/embeddings-text--embedding--3--small-412991)

## Contenido

- [El proyecto en una imagen](#el-proyecto-en-una-imagen)
- [Cómo funciona](#cómo-funciona)
- [Evidencias por criterio de la consigna](#evidencias-por-criterio-de-la-consigna)
- [1. Los documentos](#1-los-documentos)
- [2. Infraestructura: el índice en Pinecone](#2-infraestructura-el-índice-en-pinecone)
- [3. Ingesta: chunks con metadatos](#3-ingesta-chunks-con-metadatos)
- [4. Recuperador híbrido: la clase RAGSystem](#4-recuperador-híbrido-la-clase-ragsystem)
- [5. Evaluación](#5-evaluación)
- [Qué aprendimos](#qué-aprendimos)
- [Costos](#costos)
- [Reproducir](#reproducir)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Glosario rápido](#glosario-rápido)
- [Créditos](#créditos)

## El proyecto en una imagen

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#9ca3af, #16a34a"}}}}%%
xychart-beta
    title "Precision@5 promedio (5 preguntas): antes y después de arreglar el tokenizador de BM25"
    x-axis ["BM25", "Pinecone", "Híbrido"]
    y-axis "Precision@5" 0 --> 1
    bar [0.52, 0.84, 0.76]
    bar [0.76, 0.84, 0.84]
```

*Gris: con el tokenizador que trae BM25 por defecto. Verde: con nuestra función `tokenize`.*

La primera vez que corrimos la evaluación, el sistema híbrido daba **peor** precisión (0.76) que la búsqueda vectorial sola (0.84). Combinar dos buscadores estaba empeorando el resultado. Al mirar qué devolvía BM25 encontramos la causa: separaba el texto solo por espacios, entonces `` `CORSMiddleware` `` (con los backticks del Markdown) y `CORSMiddleware` eran palabras distintas. Con un tokenizador que pasa a minúsculas y separa por palabras, BM25 subió de 0.52 a 0.76 y el híbrido llegó a 0.84. Este README explica cada paso.

## Cómo funciona

```mermaid
flowchart TD
    subgraph S1["1. Documentos"]
        A[("data/fastapi/*.md<br/>25 páginas de FastAPI")]
    end

    subgraph S2["2. Ingesta (una sola vez)"]
        B["Cargar y agregar metadatos<br/>doc_id · source · category"]
        C["RecursiveCharacterTextSplitter<br/>600 tokens · overlap 80"]
        D["Embeddings<br/>text-embedding-3-small · 1536"]
        E[("Pinecone Serverless<br/>namespace fastapi-docs · 153 vectores")]
    end

    subgraph S3["3. Recuperación (cada pregunta)"]
        F(["Pregunta"])
        G["BM25<br/>top 5 por palabras"]
        H["Pinecone<br/>top 5 por significado"]
        I["EnsembleRetriever<br/>RRF · pesos 0.5 / 0.5"]
        J[/"Top 5 documentos"/]
    end

    subgraph S4["4. Evaluación"]
        K[("golden_set.json<br/>5 preguntas")]
        L["Recall@5 · Precision@5"]
    end

    A --> B --> C --> D --> E
    F --> G
    F --> H
    E -.-> H
    C -.->|"mismos chunks"| G
    G --> I
    H --> I
    I --> J
    K --> F
    J --> L

    classDef docs fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ingesta fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef busqueda fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef eval fill:#fce7f3,stroke:#db2777,color:#831843

    class A docs
    class B,C,D,E ingesta
    class F,G,H,I,J busqueda
    class K,L eval

    style S1 fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    style S2 fill:#f0fdf4,stroke:#16a34a,color:#14532d
    style S3 fill:#fffbeb,stroke:#d97706,color:#78350f
    style S4 fill:#fdf2f8,stroke:#db2777,color:#831843
```

| Etapa | Pregunta que responde | Resultado |
|---|---|---|
| **1. Documentos** (azul) | ¿Sobre qué textos buscamos? | 25 páginas de FastAPI en Markdown |
| **2. Ingesta** (verde) | ¿Cómo partimos y guardamos el texto? | 153 fragmentos en Pinecone, cada uno con su texto y sus metadatos |
| **3. Recuperación** (amarillo) | ¿Cómo encontramos los fragmentos útiles? | Los 5 mejores, combinando BM25 y Pinecone |
| **4. Evaluación** (rosa) | ¿Qué tan bien funciona? | Recall@5 = 1.00 y Precision@5 = 0.84 |

## Evidencias por criterio de la consigna

Cada requisito, dónde está en el código y cómo verificarlo. Las salidas de abajo son de una corrida real (30/11/2026) contra el índice `rag-fastapi-docs`.

| # | Requisito | Dónde | Cómo verificarlo | Evidencia |
|---|---|---|---|---|
| 1 | Dataset real con metadatos | `data/fastapi/` (25 `.md`), `load_documents()` en [ingest.py](ingest.py) | `python -m pytest tests/test_ingest.py` | [A](#a-tests) |
| 2 | Índice Pinecone **Serverless**, se crea si no existe y se controla la dimensión | función `init_index()` en [init_index.py](init_index.py) | `python init_index.py` · tests con un Pinecone falso | [B](#b-índice) |
| 3 | Configuración sin secretos en el repo | [.env.example](.env.example), `.env` en [.gitignore](.gitignore), `check_env_vars()` | `cp .env.example .env` y completar | — |
| 4 | Ingesta por lotes, ids fijos, texto y metadatos en cada vector | `split_documents()`, `chunk_ids()` y el bloque principal de [ingest.py](ingest.py) | `python ingest.py` (se puede repetir sin duplicar) | [C](#c-ingesta-y-limpieza) |
| 5 | Limpieza de chunks obsoletos | `find_stale_ids()` y `delete_stale_chunks()` en [ingest.py](ingest.py) | `python ingest.py` · tests con un índice falso | [C](#c-ingesta-y-limpieza) |
| 6 | Clase `RAGSystem` con `EnsembleRetriever` (BM25 + Pinecone) | [rag_system.py](rag_system.py) | `python rag_system.py "pregunta"` | [D](#d-búsqueda-y-filtro-por-category) |
| 7 | Filtro por metadata (`category`) | `RAGSystem.search(query, category=...)`, `vector_search_kwargs()`, `build_bm25()` | `python rag_system.py "pregunta" --category advanced` | [D](#d-búsqueda-y-filtro-por-category) |
| 8 | Recall@5 y Precision@5 sobre un golden set | `recall_at_k()`, `precision_at_k()` en [evaluate.py](evaluate.py), [golden_set.json](golden_set.json) | `python evaluate.py` | [E](#e-evaluación) |
| 9 | Tests automáticos sin keys ni red | [tests/](tests/), [CI en GitHub Actions](.github/workflows/tests.yml) | `python -m pytest` | [A](#a-tests) |

### A. Tests

25 tests, sin `.env` ni conexión: Pinecone se reemplaza por objetos falsos.

```text
$ python -m pytest -q
.........................                                                [100%]
25 passed in 3.16s
```

| Archivo | Qué prueba |
|---|---|
| `tests/test_metricas.py` | Recall@5, Precision@5 y la categoría de un `doc_id` |
| `tests/test_init_index.py` | crea el índice si falta, no lo recrea si existe, corta si la dimensión no coincide, importar el módulo no llama a Pinecone |
| `tests/test_ingest.py` | 25 documentos con metadatos completos, mismo esquema en todos los chunks, ids fijos y únicos, detección y borrado de obsoletos |
| `tests/test_rag_system.py` | tokenizador de BM25, filtro por categoría en BM25 y en Pinecone, error con una categoría inválida |

### B. Índice

```text
$ python init_index.py
El indice 'rag-fastapi-docs' ya existe.
Dimension: 1536 | Metrica: cosine
{'dimension': 1536, 'metric': 'cosine',
 'namespaces': {'fastapi-docs': {'vector_count': 153}},
 'total_vector_count': 153, 'vector_type': 'dense', ...}
```

### C. Ingesta y limpieza

Para probar la limpieza se subió a mano un vector `tutorial/cors#99` (una "parte 99" que no existe) y después se corrió la ingesta:

```text
$ python ingest.py
25 documentos -> 153 chunks
Subidos 100/153
Subidos 153/153
Chunks obsoletos borrados: 1 (tutorial/cors#99)
Listo: namespace 'fastapi-docs' en el indice 'rag-fastapi-docs'.
```

### D. Búsqueda y filtro por category

```text
$ python rag_system.py "¿Cómo configuro HTTPS?" --category deployment
1. [deployment] deployment/https (parte 1) - https://fastapi.tiangolo.com/deployment/https/
2. [deployment] deployment/https (parte 2) - https://fastapi.tiangolo.com/deployment/https/
...

$ python rag_system.py "x" --category blog
rag_system.py: error: argument --category: invalid choice: 'blog' (choose from 'tutorial', 'advanced', 'deployment')
```

### E. Evaluación

```text
$ python evaluate.py
...
===== RESUMEN =====
Preguntas evaluadas: 5
Recuperador                  Recall@5  Precision@5
BM25 (lexico)                    1.00         0.76
Pinecone (semantico)             1.00         0.84
Hibrido (RAGSystem)              1.00         0.84
Hibrido + filtro category        1.00         0.84
```

## 1. Los documentos

Usamos 25 páginas de la documentación oficial de FastAPI, que está en Markdown y tiene licencia MIT. Las bajamos con `scripts/download_docs.py` y quedaron guardadas en `data/fastapi/`, para que el golden set siempre coincida con los documentos.

| Carpeta | Páginas | Ejemplos |
|---|---:|---|
| `tutorial/` | 17 | primeros pasos, parámetros, CORS, JWT, tests, tareas en segundo plano |
| `advanced/` | 5 | eventos de arranque y apagado, WebSockets, variables de entorno |
| `deployment/` | 3 | Docker, HTTPS, workers |

Elegimos FastAPI porque la documentación está llena de **nombres técnicos** (`CORSMiddleware`, `BackgroundTasks`, `PyJWT`, `BaseSettings`). Es justo el caso que menciona la consigna: los embeddings capturan bien el significado, pero a veces no distinguen un nombre exacto, y ahí es donde BM25 debería ayudar.

## 2. Infraestructura: el índice en Pinecone

`init_index.py` revisa si el índice existe y, si no, lo crea en modo Serverless. Después verifica que la dimensión coincida con la del modelo de embeddings, para no caer en el error de "mismatch de dimensiones".

```mermaid
flowchart LR
    S(["python init_index.py"]) --> Q{"¿Existe<br/>INDEX_NAME?"}
    Q -->|"No"| C["create_index<br/>dimension 1536 · cosine<br/>ServerlessSpec aws / us-east-1"]
    Q -->|"Sí"| V
    C --> V{"¿dimension<br/>== 1536?"}
    V -->|"Sí"| OK["✅ Muestra dimensión,<br/>métrica y cantidad de vectores"]
    V -->|"No"| ERR["🚫 Corta con un error"]

    classDef inicio fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef paso fill:#f3f4f6,stroke:#6b7280,color:#1f2937
    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef no fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class S inicio
    class Q,C,V paso
    class OK ok
    class ERR no
```

| Decisión | Valor | Por qué |
|---|---|---|
| Dimensión | 1536 | Es el tamaño de los vectores de `text-embedding-3-small` |
| Métrica | `cosine` | Los embeddings de OpenAI están pensados para similitud coseno |
| Modo | Serverless (aws, us-east-1) | No hay que administrar servidores y el plan gratuito lo permite |
| Namespace | `fastapi-docs` | Separa estos datos de otros que pongamos en el mismo índice |

Las keys se leen de un archivo `.env` que **no se sube a GitHub** (está en `.gitignore`).

## 3. Ingesta: chunks con metadatos

`ingest.py` carga los documentos, los parte y los sube a Pinecone.

```mermaid
flowchart LR
    M[("Archivo .md")] --> L["load_documents()<br/>doc_id · source · category"]
    L --> S["split_documents()<br/>600 tokens · overlap 80<br/>+ page (parte N)"]
    S --> E["OpenAIEmbeddings<br/>text-embedding-3-small"]
    E --> B["Lotes de 100<br/>ids fijos: tutorial/cors#2"]
    B --> P[("Pinecone<br/>vector + metadatos + texto")]

    classDef fuente fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef paso fill:#f3f4f6,stroke:#6b7280,color:#1f2937
    classDef fin fill:#dcfce7,stroke:#16a34a,color:#14532d

    class M fuente
    class L,S,E,B paso
    class P fin
```

**El texto va dentro de la metadata.** Como pide la consigna, no subimos solo el vector: `PineconeVectorStore` guarda el texto original de cada fragmento en el campo `text`. Así, cuando Pinecone devuelve un resultado, ya trae el contenido y no hace falta consultar otra base de datos.

**Todos los fragmentos tienen los mismos campos**, para no tener problemas de *schema drift* (cuando un proceso guarda `fecha` y otro `date` y los filtros dejan de funcionar):

| Campo | Ejemplo | Para qué sirve |
|---|---|---|
| `text` | el contenido del fragmento | mostrar el resultado sin otra consulta |
| `doc_id` | `tutorial/cors` | saber de qué documento viene; lo usa la evaluación |
| `source` | `https://fastapi.tiangolo.com/tutorial/cors/` | link a la fuente original |
| `category` | `tutorial`, `advanced` o `deployment` | filtrar por sección |
| `page` | `2` | qué parte del documento es (los Markdown no tienen páginas) |

**Tamaño de los fragmentos.** Usamos 600 tokens con 80 de solapamiento, dentro del rango de 500 a 800 que recomiendan los apuntes: más chicos pierden contexto y más grandes diluyen el embedding. Quedaron 153 fragmentos.

**Lotes de 100.** Subir los vectores de a uno es lento por la cantidad de llamadas a la API. Los subimos en lotes de 100, dentro del rango de 100 a 200 que recomiendan los apuntes. Cada fragmento tiene un id fijo (`tutorial/cors#2`), así que si corremos la ingesta de nuevo se pisan los mismos vectores en lugar de duplicarse.

**Limpieza de chunks obsoletos.** Los ids fijos evitan duplicados, pero no alcanzan: si borramos un documento, o si una página queda más corta y pasa de 5 partes a 3, las partes 4 y 5 siguen en Pinecone y pueden aparecer en las búsquedas. Por eso, después de subir, `delete_stale_chunks()` lista los ids del namespace (`index.list()`), los compara con los que salen de los documentos actuales y borra los que sobran, en lotes de hasta 1000. Ver la [evidencia C](#c-ingesta-y-limpieza).

## 4. Recuperador híbrido: la clase RAGSystem

`RAGSystem` arma dos recuperadores y los combina con un `EnsembleRetriever`:

| Recuperador | Cómo busca | Bueno para | Débil en |
|---|---|---|---|
| **BM25** (léxico) | Cuenta coincidencias de palabras, dándole más peso a las raras | Nombres exactos: `PyJWT`, `BaseSettings` | Sinónimos y preguntas en otro idioma |
| **Pinecone** (semántico) | Compara el significado con embeddings | Preguntas en español sobre documentación en inglés | Distinguir nombres técnicos parecidos |

```mermaid
sequenceDiagram
    autonumber
    actor U as Usuario
    participant R as RAGSystem
    participant B as BM25
    participant P as Pinecone
    participant E as EnsembleRetriever (RRF)

    U->>R: search("¿Cómo uso CORSMiddleware...?")
    R->>E: invoke(pregunta)
    E->>B: tokenize(pregunta) y buscar
    B-->>E: top 5 por palabras
    E->>P: embedding de la pregunta y buscar en fastapi-docs
    P-->>E: top 5 por significado (con texto y metadatos)
    E->>E: RRF: puntaje por posición en cada lista, pesos 0.5 / 0.5
    E-->>R: lista combinada sin repetidos
    R-->>U: los 5 primeros
```

**Por qué RRF.** El `EnsembleRetriever` combina las dos listas con *Reciprocal Rank Fusion*: cada documento suma puntos según **en qué posición** quedó en cada lista, no según su puntaje. Así no hace falta comparar un puntaje de BM25 (por ejemplo 12.4) con una similitud coseno (por ejemplo 0.81), que están en escalas distintas. Es el error que aparece en la flashcard 6 de la unidad.

**El tokenizador de BM25.** `BM25Retriever` trae por defecto un tokenizador que separa el texto solo por espacios. Con eso, en un Markdown como este:

```text
Use `CORSMiddleware` to allow **origins**.
```

los tokens son `` `CORSMiddleware` `` y `**origins**.`, con backticks, asteriscos y punto pegados. Una pregunta con `CORSMiddleware` no coincide con ninguno. Además distingue mayúsculas de minúsculas. Lo resolvimos con una función de dos líneas:

```python
def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
```

**Filtro por `category`.** Guardar la sección en la metadata solo sirve si después se usa. `RAGSystem.search(query, category="advanced")` restringe **los dos** recuperadores a esa sección:

| Recuperador | Cómo filtra |
|---|---|
| Pinecone | filtro de metadata en la consulta: `{"category": {"$eq": "advanced"}}` |
| BM25 | arma el índice solo con los chunks de esa categoría |

Si solo filtráramos Pinecone, BM25 seguiría metiendo resultados de otras secciones y RRF los mezclaría. Cada combinación se arma la primera vez que se pide y queda guardada. Una categoría que no existe corta con un error que lista las opciones válidas.

Ejemplo real, con y sin filtro:

| Pregunta | Sin filtro | `--category advanced` |
|---|---|---|
| ¿Cómo leo variables de entorno? | 3 de 5 son `advanced/settings` (se cuelan `tutorial/background-tasks` y `deployment/docker`) | 4 de 5 son `advanced/settings` |
| ¿Cómo uso dependencias con yield? | 5 de 5 son `tutorial/dependencies/dependencies-with-yield` | 0 de 5: el documento correcto está en `tutorial`, y el filtro lo deja afuera |

La segunda fila muestra la condición: **el filtro ayuda solo si la categoría es la correcta.** Por eso es opcional y lo decide quien pregunta.

## 5. Evaluación

`evaluate.py` corre las 5 preguntas de `golden_set.json` y calcula dos métricas. Cada pregunta tiene el documento donde sabemos que está la respuesta:

```json
{"pregunta": "¿Qué librería se instala para generar y verificar tokens JWT?",
 "documento_id_esperado": "tutorial/security/oauth2-jwt"}
```

| Métrica | Pregunta que responde | Cómo se calcula |
|---|---|---|
| **Recall@5** | ¿Está el documento correcto entre los 5 recuperados? | 1 si aparece, 0 si no |
| **Precision@5** | ¿Qué porcentaje de los 5 recuperados son útiles? | fragmentos del documento correcto / 5 |

Mezclamos preguntas que **nombran** un término técnico (CORSMiddleware, pydantic-settings, TLS Termination Proxy) con otras que **describen** el problema sin nombrar la herramienta: "ejecutar código al arrancar la aplicación" en FastAPI se llama *lifespan events*, pero la pregunta no lo dice.

Para ver qué aporta cada parte, `evaluate.py` mide también BM25 y Pinecone por separado:

| Pregunta | Documento esperado | BM25 | Pinecone | **Híbrido** |
|---|---|---:|---:|---:|
| Frontend en otro dominio con CORSMiddleware | `tutorial/cors` | 0.60 | 0.60 | **0.60** |
| Librería para tokens JWT | `tutorial/security/oauth2-jwt` | 1.00 | 1.00 | **1.00** |
| Código al arrancar y apagar la app | `advanced/events` | 0.40 | 0.60 | **0.60** |
| Variables de entorno con pydantic-settings | `advanced/settings` | 1.00 | 1.00 | **1.00** |
| TLS Termination Proxy y certificados | `deployment/https` | 0.80 | 1.00 | **1.00** |
| **Precision@5 promedio** | | 0.76 | 0.84 | **0.84** |
| **Recall@5 promedio** | | 1.00 | 1.00 | **1.00** |

Con el filtro por `category` (la sección del documento esperado), el híbrido también da Recall@5 = 1.00 y Precision@5 = 0.84.

**Cómo leer los resultados:**

- **Recall@5 = 1.00 en los tres.** El documento correcto apareció entre los 5 primeros en todas las preguntas.
- **CORS no puede pasar de 0.60.** Ese documento tiene solo 3 fragmentos, así que 3 de 5 es el máximo. El sistema trajo los 3.
- **La pregunta de eventos es la más difícil (0.60).** No nombra ningún término técnico, así que BM25 aporta poco (0.40) y el resultado depende casi todo de Pinecone.
- **Con estas preguntas, el híbrido iguala a Pinecone pero no lo supera.** El documento correcto ya aparecía arriba en la búsqueda semántica. Lo que sí logramos es que sumar BM25 no empeore el resultado, que era lo que pasaba antes de arreglar el tokenizador.
- **El filtro por `category` tampoco cambia el promedio (0.84).** `evaluate.py` también corre el híbrido filtrando por la sección del documento esperado. El filtro saca los fragmentos de otras secciones, pero su lugar lo ocupa otro documento de la misma sección que tampoco es el esperado. En CORS, `advanced/websockets` pasa a ser `tutorial/static-files`. En eventos, `tutorial/path-params` y `deployment/docker` pasan a ser dos fragmentos de `advanced/websockets`. Los fragmentos del documento correcto no cambian. El filtro mejora la precisión cuando la sección tiene más fragmentos útiles que los que ya aparecían, como en el ejemplo de variables de entorno de la sección 4.

## Qué aprendimos

1. **Mirar los resultados, no solo el promedio.** El 0.76 del híbrido no decía nada. Recién cuando listamos qué devolvía BM25 en cada pregunta vimos que no encontraba `CORSMiddleware`.
2. **Las opciones por defecto no siempre sirven.** El tokenizador de `BM25Retriever` está pensado para texto plano. Con Markdown y código hay que limpiar la puntuación.
3. **Combinar dos buscadores no garantiza mejorar.** Si uno de los dos funciona mal, RRF le da el mismo peso y arrastra el resultado para abajo.
4. **El techo de Precision@5 depende de los documentos.** Si un documento tiene menos de 5 fragmentos, nunca va a llegar a 1.00. Hay que tenerlo en cuenta antes de leer los números.
5. **La metadata se piensa antes de subir.** Definir los campos al principio (y guardar el texto adentro) evita tener que volver a subir todo después.

> **Ojo con leer estos resultados como definitivos.** Son 5 preguntas, así que cada una pesa un 20% del promedio: un solo error cambia mucho los números. Para comparar en serio BM25, Pinecone e híbrido haría falta un golden set de 20 o 30 preguntas, con más casos de nombres técnicos parecidos entre sí.

**Qué haríamos después:** ampliar el golden set; probar un *re-ranking* con un cross-encoder sobre los 5 resultados (flashcards 4 y 7); probar otros pesos en el `EnsembleRetriever` (por ejemplo 0.3 / 0.7); detectar la sección automáticamente a partir de la pregunta en lugar de pedirla.

## Costos

Los precios cambian: estos son aproximados y conviene revisarlos en [openai.com/api/pricing](https://openai.com/api/pricing) y [pinecone.io/pricing](https://www.pinecone.io/pricing/).

| Qué | Cuánto | Costo aproximado |
|---|---|---|
| Ingesta (una sola vez) | 153 fragmentos, ≈ 65.500 tokens de embeddings | ≈ USD 0,001 |
| Una corrida de `evaluate.py` | 15 búsquedas (5 preguntas × 3 recuperadores) | despreciable |
| Pinecone | 153 vectores en un índice Serverless | entra en el plan gratuito |

## Reproducir

**Necesitás:** Python 3.12, una cuenta de Pinecone (alcanza con el plan gratuito) y una API key de OpenAI con créditos.

```bash
git clone https://github.com/javi2481/pre-entrega-4-rag-pinecone.git
cd pre-entrega-4-rag-pinecone
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copiar la plantilla `.env.example` a `.env` **en la raíz del proyecto** (al lado de `ingest.py`, no dentro de `.venv`) y completar las keys:

```bash
cp .env.example .env             # en Windows (PowerShell): Copy-Item .env.example .env
```

```text
PINECONE_API_KEY=tu-key-de-pinecone
OPENAI_API_KEY=tu-key-de-openai
INDEX_NAME=rag-fastapi-docs
```

Después, en orden:

```mermaid
flowchart LR
    A(["python init_index.py"]) --> B(["python ingest.py"])
    B --> C(["python rag_system.py 'pregunta'"])
    B --> D(["python evaluate.py"])

    classDef infra fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef paga fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef uso fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A infra
    class B paga
    class C,D uso
```

| Comando | Qué hace |
|---|---|
| `python init_index.py` | Crea el índice si no existe y verifica la dimensión |
| `python ingest.py` | Sube los 153 fragmentos a Pinecone (se puede repetir sin duplicar) y borra los obsoletos |
| `python rag_system.py "¿Cómo uso CORSMiddleware para permitir otros dominios?"` | Muestra los 5 resultados de una pregunta |
| `python rag_system.py "¿Cómo leo variables de entorno?" --category advanced` | Lo mismo, solo dentro de una sección (`tutorial`, `advanced` o `deployment`) |
| `python evaluate.py` | Imprime el detalle por pregunta y el resumen de métricas, con y sin filtro |
| `python -m pytest` | Corre los 25 tests (no usa Pinecone ni OpenAI, no hace falta el `.env`) |

> Al importar `BM25Retriever` aparece un aviso (*DeprecationWarning*) porque `langchain-community` ya no se mantiene activamente. No es un error: la clase funciona igual.

## Estructura del repositorio

```text
.
├── data/fastapi/           # el dataset: 25 páginas de la documentación de FastAPI
│   ├── tutorial/
│   ├── advanced/
│   └── deployment/
├── scripts/
│   └── download_docs.py    # baja las páginas desde el repo de FastAPI
├── init_index.py           # crea y verifica el índice Serverless
├── ingest.py               # carga, chunking, metadatos y subida por lotes
├── rag_system.py           # clase RAGSystem: BM25 + Pinecone con EnsembleRetriever
├── evaluate.py             # Recall@5 y Precision@5 sobre el golden set
├── golden_set.json         # las 5 preguntas con su documento esperado
├── tests/
│   ├── test_metricas.py    # Recall@5 y Precision@5
│   ├── test_init_index.py  # creación y control de dimensión (Pinecone falso)
│   ├── test_ingest.py      # metadatos, ids fijos y limpieza de obsoletos
│   └── test_rag_system.py  # tokenizador y filtro por category
├── .github/workflows/
│   └── tests.yml           # corre pytest en cada push y PR
├── .env.example            # plantilla de variables de entorno (sin secretos)
├── requirements.txt
└── README.md
```

```mermaid
flowchart LR
    ENV[(".env<br/>keys + INDEX_NAME")] --> INIT["init_index.py"]
    ENV --> ING["ingest.py"]
    ENV --> RAG["rag_system.py"]
    D[("data/fastapi/")] --> ING
    INIT --> PC[("Pinecone")]
    ING --> PC
    ING -->|"load_documents()<br/>split_documents()"| RAG
    PC --> RAG
    GS[("golden_set.json")] --> EV["evaluate.py"]
    RAG -->|"RAGSystem"| EV

    classDef config fill:#f3f4f6,stroke:#6b7280,color:#1f2937
    classDef datos fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef codigo fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef salida fill:#dcfce7,stroke:#16a34a,color:#14532d

    class ENV config
    class D,GS datos
    class INIT,ING,RAG codigo
    class PC,EV salida
```

`rag_system.py` reutiliza `load_documents()` y `split_documents()` de `ingest.py` para que BM25 trabaje exactamente con los mismos fragmentos que están en Pinecone.

## Convenciones del proyecto

- **Un script por paso de la consigna**, en el orden en que se corren: `init_index.py` → `ingest.py` → `rag_system.py` → `evaluate.py`.
- **Cada script explica arriba** qué hace, qué lee, qué deja y cómo se corre.
- **Sin números sueltos:** los valores que son decisiones (tamaño de chunk, lote, pesos, dimensión) están como constantes con nombre al principio del archivo.
- **Las keys solo en `.env`**, nunca en el código ni en Git. Si falta una variable, el script corta con un mensaje que dice cuál.
- **Una sola fuente para los fragmentos:** BM25 usa las mismas funciones de `ingest.py` que generaron los vectores de Pinecone.
- **Las métricas tienen tests:** `recall_at_k` y `precision_at_k` son funciones aparte en `evaluate.py`, probadas con casos chicos en `tests/test_metricas.py`. Si se cambia cómo se calculan, los tests avisan.

## Glosario rápido

| Término | Qué significa |
|---|---|
| **Pinecone Serverless** | Base de datos vectorial en la nube que escala sola; no hay que administrar servidores |
| **Índice** | El contenedor de los vectores en Pinecone; define la dimensión y la métrica |
| **Namespace** | Una partición dentro del índice, para separar datos de distintos clientes o entornos |
| **Metadatos** | Información extra guardada junto a cada vector (fuente, categoría, texto) |
| **Chunk / fragmento** | Cada pedazo en que se parte un documento para buscarlo |
| **Embedding** | Vector de números que representa el significado de un texto |
| **BM25** | Algoritmo de búsqueda por palabras que le da más peso a las palabras raras |
| **Búsqueda híbrida** | Combinar búsqueda por palabras (BM25) y por significado (embeddings) |
| **RRF** | *Reciprocal Rank Fusion*: combina rankings usando la posición de cada resultado, no el puntaje |
| **Golden set** | Preguntas de prueba con la respuesta correcta conocida de antemano |
| **Recall@k** | Si el documento correcto aparece entre los primeros k resultados |
| **Precision@k** | Qué porcentaje de los primeros k resultados son relevantes |

## Créditos

- [FastAPI](https://github.com/fastapi/fastapi) (licencia MIT): la documentación que se usa como dataset.
- [LangChain](https://github.com/langchain-ai/langchain): `RecursiveCharacterTextSplitter`, `BM25Retriever`, `EnsembleRetriever` y `PineconeVectorStore`.
- [Pinecone](https://www.pinecone.io/): base de datos vectorial Serverless.
- [OpenAI](https://platform.openai.com/): `text-embedding-3-small`.
