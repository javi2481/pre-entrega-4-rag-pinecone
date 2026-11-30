"""Tests de la ingesta: metadatos, ids fijos y limpieza de chunks obsoletos.
No usan Pinecone ni OpenAI: la limpieza se prueba con un indice falso.

    python -m pytest
"""

from ingest import (
    REQUIRED_METADATA,
    chunk_ids,
    delete_stale_chunks,
    find_stale_ids,
    load_documents,
    split_documents,
)


def test_carga_los_25_documentos_con_metadatos_completos():
    documents = load_documents()

    assert len(documents) == 25
    for doc in documents:
        assert set(doc.metadata) == {"doc_id", "source", "category"}
        assert doc.metadata["category"] in {"tutorial", "advanced", "deployment"}
        assert doc.metadata["doc_id"].startswith(doc.metadata["category"] + "/")


def test_todos_los_chunks_tienen_el_mismo_esquema_de_metadatos():
    chunks = split_documents(load_documents())

    for chunk in chunks:
        assert set(chunk.metadata) == set(REQUIRED_METADATA)


def test_los_ids_son_fijos_y_unicos():
    chunks = split_documents(load_documents())

    primera = chunk_ids(chunks)
    segunda = chunk_ids(split_documents(load_documents()))

    assert primera == segunda  # misma entrada, mismos ids: reingestar no duplica
    assert len(set(primera)) == len(primera)
    assert "tutorial/cors#1" in primera


def test_find_stale_ids_devuelve_solo_los_que_ya_no_existen():
    existentes = ["tutorial/cors#1", "tutorial/cors#2", "tutorial/cors#9", "viejo/doc#1"]
    actuales = ["tutorial/cors#1", "tutorial/cors#2", "tutorial/nuevo#1"]

    assert find_stale_ids(existentes, actuales) == ["tutorial/cors#9", "viejo/doc#1"]


class FakeIndex:
    """Imita index.list() (devuelve paginas de ids) e index.delete()."""

    def __init__(self, pages):
        self.pages = pages
        self.deleted = []

    def list(self, namespace):
        yield from self.pages

    def delete(self, ids, namespace):
        self.deleted.append((list(ids), namespace))


def test_delete_stale_chunks_borra_los_obsoletos_del_namespace():
    index = FakeIndex(pages=[["a#1", "a#2"], ["a#3", "b#1"]])

    borrados = delete_stale_chunks(index, current_ids=["a#1", "a#2"], namespace="ns")

    assert borrados == ["a#3", "b#1"]
    assert index.deleted == [(["a#3", "b#1"], "ns")]


def test_delete_stale_chunks_no_llama_a_delete_si_no_hay_obsoletos():
    index = FakeIndex(pages=[["a#1"]])

    assert delete_stale_chunks(index, current_ids=["a#1"], namespace="ns") == []
    assert index.deleted == []
