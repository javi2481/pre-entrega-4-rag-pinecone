"""Tests de init_index(): usan un cliente de Pinecone falso, sin red ni keys.

    python -m pytest
"""

from types import SimpleNamespace

import pytest

from init_index import DIMENSION, init_index


class FakePinecone:
    """Imita los metodos de Pinecone que usa init_index()."""

    def __init__(self, existing: dict[str, int] | None = None):
        self.indexes = dict(existing or {})  # nombre -> dimension
        self.created = []

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric, spec):
        self.created.append({"name": name, "dimension": dimension, "metric": metric, "spec": spec})
        self.indexes[name] = dimension

    def describe_index(self, name):
        return SimpleNamespace(dimension=self.indexes[name], metric="cosine")


def test_crea_el_indice_serverless_si_no_existe():
    pc = FakePinecone()

    init_index(pc, "nuevo")

    assert len(pc.created) == 1
    creado = pc.created[0]
    assert creado["dimension"] == DIMENSION
    assert creado["metric"] == "cosine"
    assert creado["spec"].cloud == "aws"


def test_no_crea_nada_si_el_indice_ya_existe():
    pc = FakePinecone(existing={"existente": DIMENSION})

    info = init_index(pc, "existente")

    assert pc.created == []
    assert info.dimension == DIMENSION


def test_corta_si_la_dimension_del_indice_no_coincide():
    pc = FakePinecone(existing={"viejo": 768})

    with pytest.raises(SystemExit, match="dimension 768"):
        init_index(pc, "viejo")


def test_importar_el_modulo_no_llama_a_pinecone(monkeypatch):
    """init_index.py ya no corre al importarse: solo define la funcion."""
    import importlib

    import init_index as modulo

    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    importlib.reload(modulo)  # si corriera codigo al importar, fallaria por la key
