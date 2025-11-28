# delete_label_neo4j.py

from neo4j import GraphDatabase

NEO4J_URI = "bolt://3.90.143.84:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"   # cambia si es necesario

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def delete_label(label_name: str):
    with driver.session() as session:
        session.run(f"""
        MATCH (n:{label_name})
        DETACH DELETE n
        """)
    print(f"✔ Todos los nodos con label '{label_name}' fueron eliminados.")


if __name__ == "__main__":
    # EJEMPLOS:
    # delete_label("Fragmento")
    # delete_label("Documento")
    # delete_label("Imagen")

    delete_label("Imagen")   # <-- cámbialo según lo que quieras borrar
