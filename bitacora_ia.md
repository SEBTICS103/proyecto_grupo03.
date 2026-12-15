# Bitácora de uso de IA generativa (Grupo 3)

Regla del curso: documentar **en qué se usó IA, qué se aceptó, qué se corrigió y cómo se verificó**.

## 1. Herramientas

| Herramienta | Uso |
|---|---|
| Claude (Anthropic), asistente de chat | Generó la primera versión del repositorio a partir de la consigna y las guías de laboratorio. El grupo definió las decisiones de diseño (sección 2), revisó el código con ayuda de Claude, comprobó cada observación con `pytest` o a mano, y verificó que informe, README y ficha del modelo coincidieran. |
| Qwen vía Ollama (local) | Es **parte del producto**: el chatbot lo usa para entender frases libres y redactar explicaciones. No se usó para escribir el proyecto. |

## 2. Qué decisiones tomó el grupo (no la IA)

- Escenario 1 (heladas), ruta D (red neuronal → chatbot) y definición de helada: temperatura mínima ≤ 0 °C.
- Modelo de lenguaje local (Ollama) en vez de un servicio con API key; interfaz con Gradio.
- Trabajar primero con datos sintéticos declarados.

## 3. Correcciones y verificaciones durante el desarrollo

| # | Qué propuso la IA / qué falló | Qué se corrigió | Cómo se verificó |
|---|---|---|---|
| 1 | La API cargaba TensorFlow en la **primera** consulta; el chatbot tardaba más que su límite de espera y mostraba «API apagada» aunque estaba viva. | La API carga el modelo al arrancar (`lifespan` en `api.py`). | Prueba integrada API + Gradio + cliente: la interfaz reportó «conectada». |
| 2 | «¿Y con viento fuerte?» se interpretaba como una **corrección de datos** y cambiaba el dato real en vez de simular. | Se añadió la regla `^y (con\|en\|sin…)` a la detección de simulación y el caso C32. | Caso C32 y `test_simular_no_cambia_los_datos_reales`. |
| 3 | La explicación «¿por qué?» cortaba una frase de la fuente («Hay dos tipos principales.»). | Se agregó un campo `resumen` a la entrada de la base de conocimiento. | Revisión de la conversación de prueba. |
| 4 | Un error de precedencia en una expresión (`+ ... if causa else ""`) podía vaciar todo el texto de «¿por qué?». | Se separó en un `if` explícito. | Conversación de prueba completa. |
| 5 | Una prueba de `agregar_objetivo` estaba mal escrita (contaba 2 filas; el código correcto devuelve 1). | Se corrigió la **prueba**, no el código, tras razonar el caso a mano. | Se revisó a mano qué días tienen un «mañana» consecutivo. |
| 6 | Los umbrales de daño por cultivo y etapa **no se encontraron en las fuentes consultadas**. | **No se inventaron**: `cultivos.json` los deja en `null` y el chatbot lo dice con honestidad. | `test_no_inventa_el_umbral_de_dano_si_no_esta_en_el_catalogo`. |
| 7 | En la prueba, la red (recall 87.8 %) rindió casi igual que la regresión logística (89.1 %). | Se **reporta tal cual**; no se ajustó nada para «ganarle» a la línea base. | `modelos/ficha_modelo.json`, `docs/comparacion_modelos.png`. |
| 8 | Se consultaron fuentes para la definición de helada, la época (mayo a agosto en la sierra central) y las intensidades. | Solo se incluyó en `conocimiento.json` lo que aparece en esas fuentes, con su cita. | Sección de fuentes del informe. |

## 4. Límites de lo verificado (importante para la defensa)

- Las pruebas del chatbot (32 casos) las escribió la misma IA que escribió el código: **no son adversariales**. El grupo debe agregar
  sus propios casos difíciles, sobre todo frases reales de agricultores.
- La integración con **Ollama/Qwen real no se pudo probar** durante el desarrollo (no había Ollama en el entorno de la IA).
  Se probó con un servidor falso. El grupo debe probarla con su Qwen y anotar aquí qué pasó.
- `descargar_datos.py` **no se probó contra la API real de Open-Meteo** (sin internet en el entorno); se probó con respuestas simuladas.
- Las referencias bibliográficas del informe deben abrirse y verificarse una por una.
- Las pruebas con 5 personas y la coevaluación **no están hechas**: las hace el grupo.

## 5. Registro del grupo (completar)

| Fecha | Quién | Para qué se usó IA | Qué se aceptó | Qué se corrigió | Cómo se verificó |
|---|---|---|---|---|---|
| | | | | | |
