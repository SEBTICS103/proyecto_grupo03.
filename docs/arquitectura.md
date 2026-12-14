# Arquitectura (E3)

Escenario 1 · Ruta D: **red neuronal → chatbot**. Diagramas: `arquitectura.png` y `flujo_chatbot.png`
(se regeneran con `python -m heladas.diagramas`).

```mermaid
flowchart LR
    U[Agricultor] --> G[Interfaz Gradio]
    G --> C[Chatbot: nlu + estado]
    C -- "JSON: zona, temp_max, temp_min, nubosidad, viento, mes" --> K[ClienteModelo]
    K -- HTTP --> A[API FastAPI /predecir]
    A --> P[Predictor: escalador + MLP .keras + ficha.json]
    P -- "probabilidad, nivel, umbral" --> A
    C <-- "frase libre / JSON validado" --> L[Ollama - LLM local]
    C --- F[(conocimiento.json / cultivos.json)]
    C -. "persona / 3 fallos" .-> H[Persona]
```

## Qué viaja entre componentes

| De → a | Formato | Contenido |
|---|---|---|
| Chatbot → ClienteModelo → API | JSON (HTTP POST `/predecir`) | `zona`, `temp_max`, `temp_min`, `nubosidad` (%), `viento` (km/h), `mes` |
| API → Chatbot | JSON | `probabilidad`, `helada_probable`, `umbral`, `nivel`, `fuente_datos`, `version_modelo` |
| Chatbot → LLM (Ollama) | JSON de chat | Texto base ya calculado (para redactar) o frase libre (para clasificar) |
| LLM → Chatbot | Texto / JSON | Se **valida**: valores permitidos y ningún número nuevo |

El chatbot traduce lo que dice el agricultor a números: cielo `despejado/parcial/nublado` → 10/50/90 % y viento
`calmo/suave/fuerte` → 3/8/18 km/h (`config.py`). El mes sale de la fecha del sistema.

## Qué pasa si un componente falla

| Falla | Comportamiento |
|---|---|
| API apagada o modelo sin cargar | El chatbot lo detecta (`ModeloNoDisponible`), **no inventa** la predicción, avisa y ofrece reintentar («sí») o derivar a una persona. |
| Ollama apagado | El chatbot sigue con reglas y textos fijos (sin redacción del LLM). |
| El LLM inventa cifras o responde en otro idioma | Se descarta su texto y se usa el texto base. |
| Entrada inválida | La API responde 422 y el chatbot valida antes y re-pregunta. |
| El usuario no se entiende | Fallback en 3 niveles y derivación a una persona. |

## Decisiones de diseño

- **Reglas para lo crítico, LLM para entender y redactar** (regla de oro de la Semana 7): el riesgo sale solo de la red neuronal.
- **Una sola función de características** (`caracteristicas.py`) para entrenar y para predecir: evita el desfase entrenamiento/servicio.
- **El umbral vive en la ficha del modelo**, no en el código: cambia al reentrenar con datos reales.
- **Partición temporal** y escalador ajustado solo con entrenamiento: sin fuga de información.
