# Alerta de heladas para cultivos del Valle del Mantaro

**Proyecto Final · Tecnologías Emergentes (ISO46B) · Facultad de Ingeniería de Sistemas, UNCP · Grupo 3**

Integrantes: Huatuco Buendía Sebastián · Barzola Chancasanampa Marlit · Palacios Meza Briyid

Escenario 1 (ruta D, **red neuronal → chatbot**): una red neuronal estima la probabilidad de helada de la próxima
noche y un chatbot conversacional (modelo de lenguaje local con Ollama) pregunta los datos de a uno, consulta al modelo
por una API, explica el resultado a un agricultor y deriva a una persona cuando no entiende.

> ⚠️ **Prototipo académico.** El modelo incluido se entrenó con datos **sintéticos declarados** (no son mediciones
> reales) y no reemplaza los avisos oficiales del SENAMHI. Para datos reales vea el paso 3.

## 1. Requisitos

- Python **3.10 a 3.12** y Git. (TensorFlow puede no tener versión para Python 3.13.)
- [Ollama](https://ollama.com) con un modelo ya descargado (por ejemplo Qwen). Es opcional: sin Ollama el chatbot
  funciona solo con reglas.

## 2. Instalación (desde cero)

**Windows (PowerShell)**

```powershell
cd proyecto_grupo03
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

**macOS / Linux**

```bash
cd proyecto_grupo03
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> Si PowerShell bloquea el script de activación: `Set-ExecutionPolicy -Scope Process Bypass` y vuelva a activar.
> TensorFlow pesa varios cientos de MB; la instalación puede tardar.

## 3. Datos y entrenamiento del modelo

El repositorio ya trae `datos/heladas_sintetico.csv` y un modelo entrenado en `modelos/`. **Recomendado: reentrene en su
computadora** (tarda menos de 1 minuto) para evitar incompatibilidades entre versiones de Keras:

```bash
python -m heladas.entrenar
```

Imprime la comparación de modelos (trivial, persistencia, regresión logística y red neuronal), guarda
`modelos/modelo_helada.keras`, `modelos/escalador.joblib`, `modelos/ficha_modelo.json` y las gráficas en `docs/`.

**Para usar datos REALES** (requiere internet; Open-Meteo no pide clave):

```bash
python -m heladas.descargar_datos --anios 10   # crea datos/heladas_real_openmeteo.csv
python -m heladas.entrenar                      # usa automáticamente el CSV real si existe
```

Con datos reales, las métricas cambian: **use esas** en el informe y revise el umbral de la ficha.

## 4. Modelo de lenguaje (Ollama)

1. Abra Ollama (en Windows queda en segundo plano; si no, ejecute `ollama serve` en otra terminal).
2. Vea qué modelo tiene instalado: `ollama list` (por ejemplo `qwen2.5:3b`).
3. Si no tiene ninguno: `ollama pull qwen2.5:3b`.

El chatbot **detecta solo** el modelo instalado (prefiere Qwen). Para forzar uno:

```powershell
# Windows (PowerShell)
$env:OLLAMA_MODEL = "qwen2.5:3b"
# macOS / Linux
# export OLLAMA_MODEL=qwen2.5:3b
```

o con el argumento `--ollama-modelo qwen2.5:3b` en el paso 5.

## 5. Ejecutar el sistema (dos terminales, con el entorno activado)

**Terminal 1: API del modelo**

```bash
python -m heladas.api
```

**Terminal 2: chatbot web**

```bash
python -m heladas.app_gradio
```

Abra <http://127.0.0.1:7860>. Al arrancar, la consola indica si la API y Ollama fueron detectados.
Si el LLM se siente lento: `python -m heladas.app_gradio --sin-redaccion-llm` (lo usa solo para entender frases
libres) o `--sin-llm` (solo reglas).

Contacto de derivación a una persona (configúrelo antes de la defensa):

```powershell
$env:HELADAS_CONTACTO = "Ing. Nombre Apellido - Agencia Agraria Huancayo, tel. ..."
```

### Prueba del cable (para la defensa)

1. Con todo funcionando, haga una consulta completa: obtiene un resultado con porcentaje.
2. **Apague la API** (Ctrl+C en la terminal 1) y confirme otra consulta: el chatbot dice que no puede consultar el modelo y
   **no inventa** una predicción; ofrece reintentar o una persona.
3. Vuelva a levantar la API y escriba «sí»: la consulta se reintenta y funciona.

## 6. Pruebas

```bash
python -m pytest -v            # toda la batería (datos, modelo, API, chatbot, 32 casos, prueba del cable)
python -m heladas.evaluar_chatbot   # métricas del chatbot: resolución, fallback, derivación
```

Las pruebas entrenan su propio modelo pequeño en una carpeta temporal: no dependen de `modelos/`.

## 7. Pruebas con usuarios (E6)

Siga `evidencias/plantilla_prueba_usuarios.md`, llene `evidencias/pruebas_usuarios.csv` (mínimo 5 personas ajenas al
grupo) y ejecute `python -m heladas.usabilidad`.

## 8. Ejemplos para probar el chatbot

- `empezar` (preguntas guiadas de a una)
- `¿Va a helar? Estoy en Jauja con papa en floración, mínima 1 y máxima 17, cielo despejado y sin viento`
- Después del resultado: `¿por qué?` · `¿qué hago?` · `¿y si está nublado?` · `¿qué tan confiable eres?`
- Dudas generales: `¿qué es una helada?` · `¿cuándo hay heladas?`
- `persona` en cualquier momento para hablar con alguien.

## 9. Estructura del repositorio

```
proyecto_grupo03/
├── README.md
├── requirements.txt · pyproject.toml · .gitignore
├── src/heladas/
│   ├── config.py            constantes, zonas, rutas, servicios (por variables de entorno)
│   ├── datos.py             generador sintético declarado, objetivo sin fuga, partición temporal
│   ├── caracteristicas.py   características (una sola función para entrenar y predecir)
│   ├── metricas.py          recall/F2 y elección del umbral
│   ├── entrenar.py          líneas base + MLP + ficha JSON
│   ├── predictor.py · api.py   modelo guardado y API FastAPI
│   ├── nlu.py · chatbot.py     comprensión (reglas + LLM validado) y diálogo
│   ├── ollama_cliente.py · cliente_modelo.py   conexión con el LLM y con la API
│   ├── app_gradio.py        interfaz web
│   ├── descargar_datos.py   datos reales de Open-Meteo
│   ├── evaluar_chatbot.py · usabilidad.py · diagramas.py · informe.py · simulacion.py
├── tests/                   pruebas con pytest
├── datos/                   dataset sintético, conocimiento.json, cultivos.json, casos de prueba del chatbot
├── modelos/                 modelo .keras, escalador y ficha_modelo.json
├── docs/                    arquitectura.md/.png, flujo_chatbot.png, curvas y comparación de modelos
├── evidencias/              métricas del chatbot y plantilla de pruebas de usuario
├── bitacora_ia.md
└── informe.pdf
```

## 10. Limitaciones conocidas

- Datos sintéticos por defecto: las métricas no describen el mundo real hasta reentrenar con datos reales.
- `datos/cultivos.json` tiene los umbrales de daño por cultivo y etapa **vacíos a propósito** (no se inventan):
  complételos con la Tabla 2.2 del Atlas de Heladas del Perú (SENAMHI-FAO, 2010).
- El modelo no distingue heladas por advección ni conoce el microclima de cada chacra.
- El chatbot solo habla español; el quechua queda como mejora futura.

## 11. Licencia

Uso académico (UNCP). Defina la licencia final del repositorio con su docente (por ejemplo MIT).
