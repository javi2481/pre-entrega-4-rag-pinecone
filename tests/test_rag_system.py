"""Tests de las piezas de RAGSystem que no necesitan Pinecone ni OpenAI:
el tokenizador de BM25 y el filtro por categoria.

    python -m pytest
"""

import pytest

from ingest import load_documents, split_documents
from rag_system import CATEGORIES, build_bm25, tokenize, validate_category, vector_search_kwargs


@pytest.fixture(scope="module")
def chunks():
    return split_documents(load_documents())


def test_tokenize_quita_backticks_y_pasa_a_minusculas():
    assert tokenize("Use `CORSMiddleware` to allow **origins**.") == [
        "use",
        "corsmiddleware",
        "to",
        "allow",
        "origins",
    ]


def test_bm25_sin_filtro_encuentra_el_documento_por_nombre_tecnico(chunks):
    bm25 = build_bm25(chunks, k=5)

    resultados = bm25.invoke("CORSMiddleware allow_origins")

    assert resultados[0].metadata["doc_id"] == "tutorial/cors"


@pytest.mark.parametrize("category", CATEGORIES)
def test_bm25_con_filtro_solo_devuelve_esa_categoria(chunks, category):
    bm25 = build_bm25(chunks, k=5, category=category)

    resultados = bm25.invoke("how to configure the application")

    assert resultados
    assert {doc.metadata["category"] for doc in resultados} == {category}


def test_pinecone_sin_categoria_no_lleva_filtro():
    assert vector_search_kwargs(k=5) == {"k": 5}


def test_pinecone_con_categoria_filtra_por_metadata():
    assert vector_search_kwargs(k=5, category="advanced") == {
        "k": 5,
        "filter": {"category": {"$eq": "advanced"}},
    }


def test_categoria_invalida_corta_con_un_error_claro():
    with pytest.raises(ValueError, match="tutorial, advanced, deployment"):
        validate_category("blog")


def test_categoria_none_es_valida():
    assert validate_category(None) is None
