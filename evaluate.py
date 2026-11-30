"""Paso 3: evalua el RAGSystem con Recall@5 y Precision@5 sobre el golden set.

Ademas del sistema hibrido, evalua BM25 y Pinecone por separado para ver
que aporta cada uno, y el hibrido filtrando por la categoria (seccion) del
documento esperado, como si el usuario indicara en que seccion buscar.

Lee:  golden_set.json (preguntas con su documento esperado) y el indice de Pinecone
Deja: imprime en consola el detalle por pregunta y un resumen de las metricas

    python evaluate.py
"""

import json
import sys

from rag_system import RAGSystem

K = 5


def recall_at_k(retrieved_ids, expected, k=K):
    """Recall@k: 1 si el documento esperado esta entre los primeros k recuperados, 0 si no.
    Ejemplo: recall_at_k(["a", "b"], "b") -> 1
    """
    return 1 if expected in retrieved_ids[:k] else 0


def precision_at_k(retrieved_ids, expected, k=K):
    """Precision@k: que parte de los primeros k recuperados son del documento esperado.
    Divide siempre por k, aunque se hayan recuperado menos resultados.
    Ejemplo: precision_at_k(["a", "a", "b", "c", "a"], "a") -> 0.6
    """
    return retrieved_ids[:k].count(expected) / k


def categoria_de(doc_id):
    """La categoria es la primera carpeta del doc_id: "advanced/events" -> "advanced"."""
    return doc_id.split("/")[0]


def evaluar(buscar, golden_set, mostrar_detalle=False):
    """Devuelve (recall promedio, precision promedio).
    buscar(item) recibe un item del golden set y devuelve los documentos recuperados."""
    recalls = []
    precisions = []

    for item in golden_set:
        expected = item["documento_id_esperado"]
        results = buscar(item)[:K]
        retrieved_ids = [doc.metadata["doc_id"] for doc in results]

        recall = recall_at_k(retrieved_ids, expected)
        precision = precision_at_k(retrieved_ids, expected)
        recalls.append(recall)
        precisions.append(precision)

        if mostrar_detalle:
            print(f"\nPregunta: {item['pregunta']}")
            print(f"  Esperado:    {expected}")
            print(f"  Recuperados: {retrieved_ids}")
            print(f"  Recall@{K}: {recall} | Precision@{K}: {precision:.2f}")

    return sum(recalls) / len(recalls), sum(precisions) / len(precisions)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # para que la consola de Windows muestre acentos

    with open("golden_set.json", encoding="utf-8") as f:
        golden_set = json.load(f)

    rag = RAGSystem(k=K)
    bm25_retriever, vector_retriever = rag.retriever.retrievers

    print("===== DETALLE DEL SISTEMA HIBRIDO =====")
    recall, precision = evaluar(lambda item: rag.search(item["pregunta"]), golden_set, mostrar_detalle=True)

    def hibrido_con_filtro(item):
        categoria = categoria_de(item["documento_id_esperado"])
        return rag.search(item["pregunta"], category=categoria)

    print("\n===== RESUMEN =====")
    print(f"Preguntas evaluadas: {len(golden_set)}")
    print(f"{'Recuperador':<28} Recall@{K}  Precision@{K}")
    for nombre, retriever in [("BM25 (lexico)", bm25_retriever), ("Pinecone (semantico)", vector_retriever)]:
        r, p = evaluar(lambda item, ret=retriever: ret.invoke(item["pregunta"]), golden_set)
        print(f"{nombre:<28} {r:>8.2f}  {p:>11.2f}")
    print(f"{'Hibrido (RAGSystem)':<28} {recall:>8.2f}  {precision:>11.2f}")
    r, p = evaluar(hibrido_con_filtro, golden_set)
    print(f"{'Hibrido + filtro category':<28} {r:>8.2f}  {p:>11.2f}")
