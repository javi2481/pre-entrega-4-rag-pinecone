"""Tests de las metricas de evaluate.py. No usan Pinecone ni OpenAI.

    python -m pytest
"""

from evaluate import categoria_de, precision_at_k, recall_at_k


def test_categoria_de_toma_la_primera_carpeta_del_doc_id():
    assert categoria_de("tutorial/security/oauth2-jwt") == "tutorial"


def test_recall_vale_1_si_el_documento_esta_en_el_top_5():
    assert recall_at_k(["a", "b", "c", "d", "e"], "c") == 1


def test_recall_vale_0_si_el_documento_aparece_despues_del_puesto_5():
    assert recall_at_k(["a", "b", "c", "d", "e", "esperado"], "esperado") == 0


def test_precision_cuenta_los_chunks_del_documento_correcto():
    assert precision_at_k(["a", "a", "b", "c", "a"], "a") == 0.6


def test_precision_divide_por_5_aunque_haya_menos_resultados():
    assert precision_at_k(["a"], "a") == 0.2


def test_precision_vale_0_si_no_aparece_el_documento():
    assert precision_at_k(["b", "c", "d", "e", "f"], "a") == 0
