# Anexo. Uso de asistencia de IA

El código de este repositorio se desarrolló con asistencia de Claude (Anthropic), usado como herramienta de programación.

**Decisiones.** El plan de trabajo se presentó como una lista de preguntas de diseño (D1 a D13) con opciones, ventajas y desventajas. Las opciones las eligió el estudiante, entre ellas reescribir todo el pipeline en un repositorio nuevo, cargar DINOv2 desde `torch.hub` con el commit fijado, recortar la red bloque a bloque, usar el protocolo oficial de resolución, usar un vocabulario por dominio interior y escribir un k-means propio.

**Código generado.** Los módulos de `vpr/`, los tests, las configuraciones y los scripts se generaron con la herramienta a partir de esas decisiones y de la lectura del paper y del código público de AnyLoc. No se copió código del repositorio original. Ese repositorio se usa solo dentro de `tests/test_vlad_vs_anyloc.py` como referencia numérica.

**Verificación.** Cada componente tiene tests que lo comparan con una referencia independiente:
- las facetas extraídas coinciden con las capas internas de DINOv2 (`get_intermediate_layers`, hooks sobre `attn.qkv`, token CLS de `forward_features`),
- el VLAD coincide con la implementación oficial de AnyLoc a 1e-5 y con una versión escrita con loops,
- el k-means recupera clusters conocidos y su inercia queda a no más de 2 % de la de scikit-learn,
- el ground truth, el preprocesamiento y el Recall se prueban con ejemplos armados a mano,
- una prueba de punta a punta corre el pipeline completo sobre datos sintéticos.

**Resultados.** Las cifras del informe salen de corridas en el PC del laboratorio con pesos preentrenados y los datasets reales. Cada fila del CSV de resultados registra la configuración completa y el commit del código, y puede regenerarse con el comando indicado en el README.
