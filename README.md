# Chatbot UPQ 🎓

Chatbot que responde preguntas frecuentes sobre la **Universidad Politécnica de Querétaro** usando **aprendizaje supervisado** (TF-IDF + SVM / Regresión Logística). Todo corre localmente; no usa APIs externas.

**Equipo (TIID 213):** Francisco Javier Guerrero Aguilar · Edgar Uriel Vázquez Martínez · Bernardo García Fragoso
**Materia:** Fundamentos de Inteligencia Artificial

## Estructura

```
chatbot-upq/
├── data/corpus_upq.csv          # corpus: texto, intencion, respuesta, respuesta_en, fuente (27 intenciones, 1296 preguntas en español e inglés)
├── notebooks/entrenamiento.ipynb # carga, limpieza, TF-IDF, comparativa SVM vs Regresión Logística
├── models/                       # modelo.pkl, vectorizador.pkl, respuestas.pkl, respuestas_en.pkl, fuentes.pkl, matrices_confusion.png
├── ui/orbe_pensando.html         # orbe animado (WebGL) que se muestra mientras el bot "piensa"
├── .streamlit/config.toml        # tema oscuro de la interfaz
├── app.py                        # interfaz Streamlit: carga el modelo, recibe la pregunta, aplica el fallback y responde
├── logica.py                     # lógica de apoyo: limpieza, idioma, filtro por tema, umbrales y recorte de la respuesta
└── requirements.txt
```

## Cómo ejecutarlo

Requisitos: **Python 3.11 o superior** y Git.

1. Clonar e instalar dependencias:
   ```bash
   git clone https://github.com/pacopicks/chatbot-upq.git
   cd chatbot-upq
   python -m venv venv
   # Windows:  venv\Scripts\activate
   # Mac/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. (Opcional) Reentrenar el modelo. Abre el notebook y ejecuta todas las celdas:
   ```bash
   cd notebooks
   jupyter notebook entrenamiento.ipynb
   cd ..
   ```
   Esto vuelve a generar los `.pkl` en `models/`.
3. Levantar el chat:
   ```bash
   streamlit run app.py
   ```
   Se abre en `http://localhost:8501`.

## Resultados

| Modelo | F1 macro (prueba 80/20) | F1 macro (validación cruzada 5-fold) |
|---|---|---|
| **SVM lineal (seleccionado, C = 5)** | 0.816 | 0.811 |
| Regresión Logística (C = 10) | 0.822 | 0.804 |

El parámetro de regularización `C` de cada algoritmo se eligió con **GridSearchCV** (validación cruzada de 5 folds sobre el conjunto de entrenamiento). Se selecciona el modelo con mayor F1 en **validación cruzada** (más estable que un solo split de 260 preguntas). Las matrices de confusión están en `models/matrices_confusion.png` y el análisis de errores (F1 por intención, exactitud por idioma) en el notebook.

> Si se reentrena, el notebook usa `random_state=42` para que los resultados sean reproducibles. Las versiones de `requirements.txt` están fijadas porque los `.pkl` deben cargarse con la misma versión de scikit-learn con la que se entrenaron.

## Cómo funciona

1. **Preprocesamiento:** minúsculas, eliminación de acentos y signos.
2. **Vectorización:** TF-IDF de palabras (1-2 gramas) + TF-IDF de caracteres (2-4 gramas) para tolerar faltas de ortografía.
3. **Modelos comparados:** SVM lineal (calibrado para obtener probabilidades) y Regresión Logística, con el mismo split 80/20 estratificado y el mismo procedimiento de evaluación. El parámetro `C` de cada uno se ajusta con GridSearchCV; se comparan precisión, recall, F1 macro, matrices de confusión y validación cruzada, y se selecciona el de mayor F1 en validación cruzada.
4. **Respuesta precisa:** de la respuesta oficial de la intención detectada, la app devuelve solo la oración que mejor coincide con la pregunta (similitud TF-IDF de caracteres), para no dar más información de la que se pidió. Si la pregunta es una sola palabra (*"becas"*) muestra la respuesta completa; si es general (*"¿qué carreras hay?"*) muestra la oración principal; los datos de contacto (correo, extensión) solo se dan cuando la pregunta los pide. Los saludos al inicio (*"hola, ¿cómo saco el TSU?"*) se ignoran al clasificar.
5. **Bilingüe:** el corpus tiene preguntas en español e inglés y cada intención tiene su respuesta en ambos idiomas. La app detecta el idioma de la pregunta, o el usuario lo elige en el menú de la barra de preguntas (Automático / Español / English).
6. **Filtrado por tema:** en el menú de la barra de preguntas se elige un tema (Admisión y carreras, Becas y pagos, Calendario y trámites, Estadías/servicio/titulación, Inglés y movilidad, Vida en el campus, Ubicación y contacto, Sobre la UPQ) o **Todos los temas**. Con un tema elegido el bot solo contesta sobre él: si la pregunta encaja con el tema elegido con confianza de al menos 0.35, se contesta dentro de él; si es claramente de otro tema, lo dice y ofrece un botón *"Cambiar a …"* que cambia de tema y vuelve a contestar. Los temas agrupan las intenciones en `CATEGORIAS` dentro de `logica.py`.
7. **Fuentes:** si se le pregunta *"¿de dónde sacaste esto?"*, el bot explica de dónde viene su información y agrega la fuente registrada en el corpus para la respuesta anterior (`models/fuentes.pkl`).
8. **Fallback:** si la confianza es menor a `UMBRAL = 0.35`, o si la intención es `fuera_de_tema`, el bot responde *"Lo siento, no tengo información sobre eso..."*.

## Agregar o corregir información

Edita `data/corpus_upq.csv` (columna `respuesta` para la info y `texto` para más variantes de pregunta), vuelve a ejecutar el notebook y reinicia la app.

## Fuentes

Cada fila del CSV indica su fuente en la columna `fuente`: convocatoria de admisión 2026, calendario escolar SEP26-AGO27, convocatorias de reinscripción y titulación, lineamientos de becas, reglamento de estudios, fichas de carrera y directorio institucional publicados en https://www.upq.mx; misión, visión e historia (upq.mx/Institucion); catálogo de cuotas y trámites del Sistema Integral de Información (SII) de la UPQ; decreto de creación (La Sombra de Arteaga, 2005), publicaciones del Instagram oficial @soyupq (octubre-noviembre 2026); Cuenta Pública 2025 del Gobierno de Querétaro y DataMéxico. Las intenciones `vida_academica`, `servicios_campus`, `salud_bienestar` y `bolsa_trabajo`, y parte de estadías, servicio social, inglés y trámites, se completaron con información de alumnos del grupo TIID 213. Las intenciones `fuera_de_tema`, `capacidades_bot` y `fuentes` son del equipo: sirven para que el bot reconozca preguntas ajenas a la UPQ y preguntas sobre el propio bot.

## Intenciones

admision · becas · calendario_escolar · oferta_educativa · orientacion_vocacional · costos_pagos · reinscripcion · estadias · servicio_social · titulacion · ingles_idiomas · movilidad_intercambio · servicios_escolares · ubicacion_transporte · contacto_horarios · biblioteca_actividades · vida_academica · servicios_campus · salud_bienestar · bolsa_trabajo · institucional · capacidades_bot · fuentes · saludo · despedida · agradecimiento · fuera_de_tema
