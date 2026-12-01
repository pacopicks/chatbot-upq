"""Lógica de apoyo del Chatbot UPQ (sin interfaz).

Funciones que usa app.py para convertir la predicción del modelo en una respuesta:
- limpiar(): el mismo preprocesamiento que se usó en el entrenamiento.
- detectar_idioma(): elige si se responde en español o inglés.
- respuesta_precisa(): de la respuesta oficial de la intención, devuelve la oración
  que mejor contesta la pregunta.
- responder(): clasifica la intención, aplica el filtro por tema y el fallback
  por umbral de confianza.
"""
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

UMBRAL = 0.35          # confianza mínima de la intención; debajo se responde con fallback
UMBRAL_DETALLE = 0.12  # similitud mínima para recortar la respuesta a una oración
FALLBACK = {
    "es": ("Lo siento, no tengo información sobre eso. Solo puedo responder preguntas "
           "sobre la Universidad Politécnica de Querétaro (UPQ)."),
    "en": ("Sorry, I don't have information about that. I can only answer questions "
           "about the Universidad Politécnica de Querétaro (UPQ)."),
}

# Temas para el filtrado: agrupan las intenciones de contenido del corpus.
# "todos" no filtra. Las intenciones sociales y fuera_de_tema funcionan en cualquier tema.
CATEGORIAS = {
    "todos":     {"es": "Todos los temas", "en": "All topics", "icono": ":material/apps:",
                  "intenciones": None},
    "admision":  {"es": "Admisión y carreras", "en": "Admission & programs", "icono": ":material/school:",
                  "intenciones": ["admision", "oferta_educativa", "orientacion_vocacional"]},
    "pagos":     {"es": "Becas y pagos", "en": "Scholarships & fees", "icono": ":material/payments:",
                  "intenciones": ["becas", "costos_pagos"]},
    "tramites":  {"es": "Calendario y trámites", "en": "Calendar & paperwork", "icono": ":material/event:",
                  "intenciones": ["calendario_escolar", "reinscripcion", "servicios_escolares"]},
    "egreso":    {"es": "Estadías, servicio y titulación", "en": "Internships & graduation",
                  "icono": ":material/work:",
                  "intenciones": ["estadias", "servicio_social", "titulacion", "bolsa_trabajo"]},
    "idiomas":   {"es": "Inglés y movilidad", "en": "English & exchange", "icono": ":material/translate:",
                  "intenciones": ["ingles_idiomas", "movilidad_intercambio"]},
    "campus":    {"es": "Vida en el campus", "en": "Campus life", "icono": ":material/local_library:",
                  "intenciones": ["vida_academica", "servicios_campus", "biblioteca_actividades",
                                  "salud_bienestar"]},
    "ubicacion": {"es": "Ubicación y contacto", "en": "Location & contact", "icono": ":material/location_on:",
                  "intenciones": ["ubicacion_transporte", "contacto_horarios"]},
    "upq":       {"es": "Sobre la UPQ", "en": "About UPQ", "icono": ":material/account_balance:",
                  "intenciones": ["institucional"]},
}
TEMA_DE = {i: c for c, d in CATEGORIAS.items() for i in (d["intenciones"] or [])}
SOCIALES = {"saludo", "despedida", "agradecimiento", "capacidades_bot", "fuentes"}
UMBRAL_TEMA = UMBRAL  # con un tema elegido, se contesta dentro de él solo si supera el mismo umbral del fallback

PALABRAS_EN = set("""the is are what where when how who which do does can i my you your
    there of to for in on at and or is it about much many any have need get
    hi hello thanks thank bye please university upq""".split())
PALABRAS_ES = set("""el la los las que donde cuando como quien cual es son hay de del para
    por en con y o mi tu cuanto cuantos puedo tengo necesito hola gracias adios
    universidad""".split())

# Sinónimos que se unifican antes de comparar la pregunta con cada oración
SINONIMOS = {
    r"\b(fundo|fundaron|fundacion|creo|creada|creacion|nacio|empezo|inicio|año|anos|antigua)\w*": " fundacion decreto ",
    r"\b(rector|rectora|director|dirige)\w*": " rectora ",
    r"\b(mascota|animal|equipo representativo)\w*": " mascota cardenales ",
    r"\b(alumnos|estudiantes|matricula)\b": " alumnos ",
    r"\b(falta|faltas|falto|asistencia|faltar)\b": " asistencia falta ",
    r"\b(cafeteria|comer|comida|comedor|kafeteria|donde como|desayunar|almorzar)\b": " cafeterias ",
    r"\b(hablas|habla|idiomas?|español|speak|languages?|spanish)\b": " idioma español ingles english spanish ",
    r"\b(estacionamiento|carro|coche|auto)\b": " estacionamiento ",
    r"\b(wifi|internet|red)\b": " wifi ",
    r"\b(perdi|perdido|perdidos|olvide|olvido)\w*": " objetos perdidos ",
    r"\b(recursamiento|recursar|etc|reprobe|repruebo|extraordinario)\w*": " recursamiento etc examen final ",
    r"\b(cuesta|cuestan|costos?|precios?|cobran|vale)\b": " cuesta precio costos ",
    r"\b(tarda|tardan|demora|tiempo|listo|lista)\b": " tarda horas listo ",
    r"\bmision\b": " mision institucion publica calidad capital humano ",
    r"\bvision\b": " vision 2030 institucion mas grande subsistema ",
    r"\b(psicologo|emocional|ansiedad|estres)\w*": " psicologo apoyo emocional ",
    r"\b(imss|seguro|nss)\b": " seguro imss ",
    r"\b(pagan|paga|sueldo|apoyo economico|remunerad\w*)\b": " apoyo economico empresa ",
    r"\b(no me reinscribo|no me inscribo|no me reinscribi|se me paso)\b": " baja temporal extemporaneas ",
    r"\b(requisitos?|necesito|necesita)\b": " necesitas requisitos ",
    r"\b(multa|multas|retraso|atraso)\b": " multa retraso libros ",
    r"\b(intensivo)\b": " curso intensivo repruebas ",
    r"\b(me titulo|titularme|titularse|titularte)\b": " titulacion automatica necesitas ",
    r"\b(empieza|empiezan|inicia|inician|comienza|comienzan)\b": " inicia empieza ",
    r"\b(tsu|tecnico superior)\b": " tsu tecnico superior universitario ",
    r"\b(telefono|numero|llamar|marcar|conmutador|phone|call)\b": " telefono conmutador ",
    r"\b(correo|email|mail|escribir)\b": " correo informes upq edu mx ",
    r"\b(cambiarme|cambiarte|cambiarse|cambio|cambiar) de carrera\b": " cambiarte de carrera tronco comun ",
    r"\b(darme|doy|pido|pedir|solicito|tramito|tramitar) (de )?(la )?baja\b": " darte de baja temporal vinculacion ",
    r"\b(dura|duran|duracion)\b": " anos meses horas ",
    r"\b(resultados?|quede|aceptaron)\b": " resultados correo redes oficiales ",
    r"\bque es (el |la )?etc\b": " evaluacion a titulo de competencia ",
    r"\b(entrar|ingresar|colocacion)\b": " colocacion nivel ",
    # inglés
    r"\b(founded|created|history|year|old)\b": " founded decree ",
    r"\b(mascot)\b": " mascot cardinals ",
    r"\b(absences?|absent|attendance)\b": " attendance absence ",
    r"\b(cafeteria|eat|food|lunch)\b": " cafeterias ",
    r"\b(parking|car)\b": " parking ",
    r"\b(lost|forgot)\b": " lost and found ",
    r"\b(retake|fail|failed|ets?)\b": " retake final exam ",
    r"\b(cost|costs|price|prices|fee|fees)\b": " costs fees ",
    r"\b(psychologist|mental|emotional|stress|anxiety)\b": " psychologist emotional support ",
    r"\b(insurance|imss)\b": " insurance imss ",
}


def limpiar(texto: str) -> str:
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9ñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def normalizar(texto: str) -> str:
    t = limpiar(texto)
    for patron, reemplazo in SINONIMOS.items():
        t = re.sub(patron, lambda m: m.group(0) + reemplazo, t)
    return t


def oraciones(respuesta: str):
    partes = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡])", respuesta)
    return [p.strip() for p in partes if p.strip()]


SALUDO_INICIAL = re.compile(
    r"^(hola+|holi+s?|buen[ao]s?( (dias|tardes|noches))?|buen dia|hey|que tal|que onda|oye|"
    r"hi|hello|hey there|good (morning|afternoon|evening))\b\s*")
PIDE_CONTACTO = re.compile(r"\b(correo|email|e mail|mail|telefono|tel|numero|extension|ext|"
                           r"informes|contacto|contactar|llamar|phone|contact)\b")

# "¿qué carreras hay?", "¿cuáles becas tiene la UPQ?", "is there a scholarship?":
# preguntas generales que se contestan con la oración principal (la primera)
GENERAL = re.compile(r"^(que|cuales|cuantas|cuantos)( \w+){1,2} (hay|tiene|tienen|ofrece|ofrecen)\b|"
                     r"^(is|are) there\b|^what \w+ (are there|does upq (have|offer))")


def quitar_saludo(texto: str) -> str:
    """'hola, ¿cómo saco el TSU?' -> 'como saco el tsu' (si queda algo después del saludo)."""
    t = limpiar(texto)
    resto = SALUDO_INICIAL.sub("", t).strip()
    return resto if resto else t


def es_contacto(frase: str) -> bool:
    """Oraciones que solo dan datos de contacto (correo, extensión)."""
    f = frase.lower()
    return (f.startswith(("informes", "information", "escribe a", "write to"))
            or bool(re.search(r"\b\d{3} \d{3} \d{4}\b", f))
            or (("@" in f or "ext." in f) and len(f.split()) <= 14))


def detectar_idioma(texto: str) -> str:
    palabras = limpiar(texto).split()
    en = sum(p in PALABRAS_EN for p in palabras)
    es = sum(p in PALABRAS_ES for p in palabras)
    return "en" if en > es else "es"


def respuesta_precisa(pregunta: str, respuesta: str) -> str:
    """Devuelve la(s) oración(es) de la respuesta que mejor contestan la pregunta.

    - Pregunta de una sola palabra ("titulación", "becas") o muy general: respuesta completa.
    - Si la pregunta pide correo/teléfono, se contesta con la oración de contacto.
    - Si no, la oración de solo contacto ("Informes: correo, ext.") nunca se elige.
    """
    frases = oraciones(respuesta)
    q = quitar_saludo(pregunta)
    if len(frases) <= 2 or (len(q.split()) <= 1 and not PIDE_CONTACTO.search(q)
                            and q not in ("mision", "vision")):
        return respuesta                   # una sola palabra ("becas"): respuesta completa
    contacto = [i for i, f in enumerate(frases) if es_contacto(f)]
    con_datos = [i for i, f in enumerate(frases)
                 if "@" in f or re.search(r"\bext\.|\b\d{3} \d{3} \d{4}\b", f)]
    if PIDE_CONTACTO.search(q) and (contacto or con_datos):  # pide correo/teléfono
        contenido = contacto or con_datos
    else:                                      # si no, nunca se contesta solo con el contacto
        contenido = [i for i, f in enumerate(frases) if not es_contacto(f)] or list(range(len(frases)))
    if len(contenido) == 1:
        return frases[contenido[0]]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    docs = [normalizar(frases[i]) for i in contenido]
    vec.fit(docs + [normalizar(q)])
    sim = cosine_similarity(vec.transform([normalizar(q)]), vec.transform(docs))[0]
    m = re.match(r"^(?:que|cuales|cuantas|cuantos) (\w+)|^(?:is|are) there (?:a |an |any )?(\w+)", q)
    if GENERAL.search(q) and m:
        # pregunta general ("¿qué carreras hay?"): la primera oración que menciona
        # ese tema, que suele ser la principal, en vez de un detalle
        raiz = (m.group(1) or m.group(2))[:4]
        for i in contenido:
            if raiz in limpiar(frases[i]):
                return frases[i]
    if re.search(r"\bmision\b", q) and re.search(r"\bvision\b", q):
        # "¿misión y visión?": se contestan las dos oraciones
        pedidas = [frases[i] for i in contenido
                   if re.match(r"(su )?(mision|vision) es\b", limpiar(frases[i]))]
        if pedidas:
            return " ".join(pedidas)
    orden = sim.argsort()[::-1]
    if sim[orden[0]] < UMBRAL_DETALLE:      # pregunta general: respuesta completa
        return respuesta
    elegidas = [contenido[orden[0]]]
    if len(orden) > 1 and sim[orden[1]] >= 0.85 * sim[orden[0]]:
        elegidas.append(contenido[orden[1]])
    return " ".join(frases[i] for i in sorted(elegidas))


def nombre_tema(cat: str, lang: str) -> str:
    return CATEGORIAS[cat][lang]


def mensaje_otro_tema(cat_pregunta: str, cat_actual: str, lang: str) -> str:
    if lang == "es":
        return (f"Esa pregunta es del tema **{nombre_tema(cat_pregunta, lang)}** y ahora "
                f"estás en **{nombre_tema(cat_actual, lang)}**. Cambia de tema o elige "
                f"**{nombre_tema('todos', lang)}** para que te conteste.")
    return (f"That question belongs to **{nombre_tema(cat_pregunta, lang)}**, but you are in "
            f"**{nombre_tema(cat_actual, lang)}**. Switch topics or choose "
            f"**{nombre_tema('todos', lang)}** and I'll answer it.")


def responder(pregunta, modelo, vectorizador, respuestas, idioma="auto", categoria="todos",
              anterior=None):
    """Devuelve (texto, intencion, confianza, tema_sugerido).
    tema_sugerido no es None cuando la pregunta es de otro tema distinto al elegido.
    anterior: intención de la respuesta previa; si preguntan "¿de dónde sacaste esto?"
    se agrega la fuente registrada en el corpus para esa intención."""
    lang = detectar_idioma(pregunta) if idioma == "auto" else idioma
    # "hola, ¿cómo saco el TSU?": el saludo no debe decidir la intención
    proba = modelo.predict_proba(vectorizador.transform([quitar_saludo(pregunta)]))[0]
    clases = list(modelo.classes_)
    i = int(proba.argmax())
    intencion, confianza = clases[i], float(proba[i])

    permitidas = CATEGORIAS[categoria]["intenciones"]
    if permitidas:
        j = max((clases.index(c) for c in permitidas), key=lambda k: proba[k])
        mejor_tema, conf_tema = clases[j], float(proba[j])
        if conf_tema >= UMBRAL_TEMA and intencion not in SOCIALES:
            # la pregunta encaja con el tema elegido: se contesta dentro de él
            intencion, confianza = mejor_tema, conf_tema
        elif confianza >= UMBRAL and intencion in TEMA_DE:
            # es claramente de otro tema: se avisa y se sugiere cambiar
            return mensaje_otro_tema(TEMA_DE[intencion], categoria, lang), intencion, confianza, TEMA_DE[intencion]
        # en otro caso sigue igual que sin filtro (saludos, fuera de tema o fallback)

    if intencion == "fuera_de_tema" or confianza < UMBRAL:   # fallback
        return FALLBACK[lang], intencion, confianza, None
    texto = respuestas[lang][intencion]
    if intencion == "fuentes":
        fuente = respuestas.get("fuente", {}).get(anterior)
        if fuente and fuente != "interno":
            fuente = fuente.rstrip(". ")
            texto += (f" La respuesta anterior viene de: {fuente}." if lang == "es"
                      else f" The previous answer comes from: {fuente}.")
        return texto, intencion, confianza, None
    if intencion in ("saludo", "despedida", "agradecimiento"):
        return texto, intencion, confianza, None
    return respuesta_precisa(pregunta, texto), intencion, confianza, None
