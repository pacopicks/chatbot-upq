"""Chatbot UPQ — interfaz Streamlit.
1) Carga el modelo entrenado (modelo.pkl + vectorizador.pkl).
2) Clasifica la intención de la pregunta y aplica fallback por umbral de confianza.
3) De la respuesta oficial de esa intención, devuelve solo la(s) oración(es) que
   mejor contestan la pregunta, para no dar más información de la que se pidió.
4) Responde en español o en inglés: detecta el idioma de la pregunta o usa el que
   el usuario elija en el menú de la barra.
5) Filtrado por tema: el usuario elige un tema (o "Todos los temas") y el bot solo
   contesta sobre ese tema; si la pregunta es claramente de otro, se lo indica.
6) Interfaz estilo "Ask Bar": saludo sobre un resplandor, una sola barra redondeada para
   preguntar (con el menú de tema e idioma), respuestas que aparecen palabra por palabra
   y un orbe animado mientras el bot "piensa" (ui/orbe_pensando.html).
La lógica de apoyo (limpieza, idioma, filtro por tema, umbrales y recorte de la
respuesta) está en logica.py; aquí solo se carga el modelo, se recibe la pregunta,
se aplica el fallback (logica.responder) y se muestra la respuesta.
Ejecutar:  streamlit run app.py
"""
import html
import random
import re
import time
from pathlib import Path

import joblib
import streamlit as st

from logica import CATEGORIAS, TEMA_DE, SOCIALES, detectar_idioma, nombre_tema, responder

PAUSA_PENSANDO = 1.2   # segundos mínimos que se ve el orbe "pensando" (el modelo responde en ms)
ORBE_HUE = 0           # rotación de color del orbe en grados (0 = morado/cian original)
BASE = Path(__file__).parent   # rutas relativas al proyecto: funciona desde cualquier carpeta
ORBE_HTML = (BASE / "ui" / "orbe_pensando.html").read_text(encoding="utf-8")
AVATAR_BOT = ":material/auto_awesome:"  # destello, como en el diseño Ask Bar

# Descripción de cada tema en el menú de la barra (como el detalle de cada modelo en Ask Bar)
DETALLES = {
    "todos":     ("Responde de cualquier tema de la UPQ", "Answers about anything at UPQ"),
    "admision":  ("Admisión, carreras y orientación vocacional", "Admission, programs and career guidance"),
    "pagos":     ("Becas, cuotas y formas de pago", "Scholarships, fees and payments"),
    "tramites":  ("Calendario, reinscripción y servicios escolares", "Calendar, re-enrollment and student services"),
    "egreso":    ("Estadías, servicio social, titulación y empleo", "Internships, social service, graduation and jobs"),
    "idiomas":   ("Inglés, idiomas y movilidad internacional", "English, languages and exchange programs"),
    "campus":    ("Vida académica, servicios, biblioteca y bienestar", "Academic life, services, library and wellbeing"),
    "ubicacion": ("Cómo llegar, transporte, contacto y horarios", "Getting there, transport, contact and hours"),
    "upq":       ("Historia, misión, visión y datos de la universidad", "History, mission, vision and facts"),
}
IDIOMAS = {"auto": "Automático / Auto", "es": "Español", "en": "English"}


@st.cache_resource
def cargar():
    """Carga el modelo, el vectorizador, las respuestas oficiales (es/en) y su fuente."""
    return (joblib.load(BASE / "models" / "modelo.pkl"),
            joblib.load(BASE / "models" / "vectorizador.pkl"),
            {"es": joblib.load(BASE / "models" / "respuestas.pkl"),
             "en": joblib.load(BASE / "models" / "respuestas_en.pkl"),
             "fuente": joblib.load(BASE / "models" / "fuentes.pkl")})


def md(texto: str) -> str:
    """Escapa '$' para que Streamlit no lo tome como fórmula LaTeX ($97 ... $129)."""
    return texto.replace("$", "\\$")


def html_orbe(modo: str, lang: str = "es") -> str:
    """HTML del orbe animado. modo: 'pensando' (pequeño, con texto) o 'fondo' (grande, sin texto)."""
    return (ORBE_HTML.replace("__TEXTO__", "Pensando" if lang == "es" else "Thinking")
                     .replace("__HUE__", str(ORBE_HUE))
                     .replace("__MODO__", modo))


def mostrar_orbe(lang: str):
    """Muestra el orbe animado con el texto 'Pensando...' / 'Thinking...'."""
    st.iframe(html_orbe("pensando", lang), height=80)  # HTML propio del proyecto, no viene del usuario


def palabra_por_palabra(texto: str):
    """Entrega la respuesta por partes (cada palabra con su espacio) para mostrarla en vivo."""
    for parte in re.findall(r"\s*\S+", texto):
        time.sleep(0.028 + random.random() * 0.04)
        yield parte


def cambiar_tema(cat: str, pregunta: str):
    """Botón 'Cambiar a ...': cambia el tema y vuelve a hacer la misma pregunta."""
    st.session_state.categoria = cat
    st.session_state.pendiente = pregunta


# Diseño "Ask Bar" (tema oscuro): fondo casi negro con un resplandor profundo, saludo que
# aparece palabra por palabra, mensajes del usuario como burbuja a la derecha y una sola
# barra redondeada para preguntar.
ESTILOS = """
<style>
[data-testid="stApp"] {
  background:
    radial-gradient(ellipse 55% 40% at 50% 50%, rgba(88, 70, 255, .12), transparent 70%),
    #0a0a0d;
  background-attachment: fixed;
  isolation: isolate;  /* el orbe de fondo (z-index -1) queda sobre este fondo y bajo el contenido */
}
/* orbe animado de fondo: capa fija detrás de todo, sin capturar clics */
.st-key-fondo { position: fixed; inset: 0; z-index: -1; pointer-events: none; opacity: .45; }
.st-key-fondo iframe { width: 100vw !important; height: 100vh !important; border: 0; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 760px; padding-bottom: 2rem; }

/* saludo: centrado en la pantalla, con la barra justo debajo */
.st-key-inicio { min-height: 52vh; justify-content: flex-end; }
.hola { text-align: center; margin: 0 0 1.6rem; }
.hola h2 {
  font-size: clamp(30px, 4.6vw, 44px); font-weight: 500; letter-spacing: -.02em;
  color: #ededf2; margin: 0; padding: 0; line-height: 1.15;
}
.hola h2 span { display: inline-block; opacity: 0; animation: entra .7s cubic-bezier(.2, .7, .2, 1) forwards; }
.hola p { color: #8e8e9a; margin: .7rem 0 0; font-size: .95rem; opacity: 0;
          animation: entra .7s .7s cubic-bezier(.2, .7, .2, 1) forwards; }
@keyframes entra { from { opacity: 0; transform: translateY(8px); filter: blur(6px); }
                   to   { opacity: 1; transform: none; filter: none; } }
@media (prefers-reduced-motion: reduce) { .hola h2 span, .hola p { animation-duration: .01s; } }

/* conversación: ocupa la pantalla para que la barra quede abajo */
.st-key-conversacion { min-height: calc(100vh - 16rem); justify-content: flex-end; }
[data-testid="stChatMessage"] { width: 100%; background: transparent; padding: .35rem 0; }
/* mensajes del usuario: burbuja a la derecha, sin avatar */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction: row-reverse; }
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; max-width: 78%; margin: 0 0 0 auto; background: rgba(255, 255, 255, .07);
  border: 1px solid rgba(255, 255, 255, .06); border-radius: 22px; padding: .55rem 1.05rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { margin: 0; }
/* respuestas: destello morado en lugar de avatar */
[data-testid="stChatMessageAvatarCustom"] { background: transparent; border: 0; color: #a99bff; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] { color: #6f6f7b; }
[data-testid="stChatMessage"] button { border-radius: 999px; }

/* la barra: una sola pieza redondeada con el menú, el texto y el botón de enviar */
.st-key-barra {
  background: #17171c; border: 1px solid rgba(255, 255, 255, .09); border-radius: 28px;
  padding: 6px 8px 6px 8px; box-shadow: 0 18px 50px -18px rgba(0, 0, 0, .8), 0 0 0 1px rgba(0, 0, 0, .3);
  transition: border-color .2s;
}
.st-key-barra:focus-within { border-color: rgba(169, 155, 255, .45); }
.st-key-barra .stChatInput > div { background: transparent; border: 0; box-shadow: none; }
.st-key-barra .stChatInput textarea { font-size: 1rem; }
.st-key-barra [data-testid="stChatInputSubmitButton"] {
  background: #ededf2; color: #0a0a0d; border-radius: 999px;
}
.st-key-barra [data-testid="stChatInputSubmitButton"]:disabled { background: rgba(255, 255, 255, .1); color: #6f6f7b; }
.st-key-barra [data-testid="stPopoverButton"] {
  background: transparent; border: 0; border-radius: 999px; color: #b4b4c0; white-space: nowrap;
}
.st-key-barra [data-testid="stPopoverButton"]:hover { background: rgba(255, 255, 255, .07); color: #ededf2; }
[data-testid="stPopoverBody"] { border-radius: 18px; background: #1b1b21; border: 1px solid rgba(255, 255, 255, .08); }
.pie { text-align: center; color: #5d5d68; font-size: .75rem; margin-top: .55rem; }

/* logo "UPQ" en la esquina: letras con contorno que se dibujan en bucle (path drawing) */
.logo-upq { position: fixed; top: 14px; left: 22px; z-index: 1000000; width: 96px; pointer-events: none; }
.logo-upq svg { display: block; width: 100%; height: auto; }
.logo-upq text { stroke-dasharray: 324 324; animation: trazo-upq 5.5s linear infinite; }
@keyframes trazo-upq { from { stroke-dashoffset: 324; } to { stroke-dashoffset: 0; } }
@media (prefers-reduced-motion: reduce) { .logo-upq text { animation: none; stroke-dasharray: none; } }
</style>
"""

# 324 = longitud exacta del trazo de "UPQ" (Arial bold, 96 px), medida con el mismo algoritmo
# del componente original: así el bucle reinicia justo cuando termina de dibujarse.
LOGO_UPQ = """
<div class="logo-upq">
  <svg viewBox="0 0 228 90" role="img" aria-label="UPQ">
    <defs><linearGradient id="grad-upq" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#8b7bff"/><stop offset="100%" stop-color="#f093fb"/>
    </linearGradient></defs>
    <text x="50%" y="50%" text-anchor="middle" dominant-baseline="middle" fill="none"
          stroke="url(#grad-upq)" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"
          font-size="96" font-weight="bold" font-family="Arial, Helvetica, sans-serif"
          letter-spacing="0.02em">UPQ</text>
  </svg>
</div>
"""

st.set_page_config(page_title="Chatbot UPQ", page_icon="🎓")
st.markdown(ESTILOS, unsafe_allow_html=True)
st.markdown(LOGO_UPQ, unsafe_allow_html=True)
with st.container(key="fondo"):
    st.iframe(html_orbe("fondo"), height=400)  # el CSS lo estira a toda la pantalla
modelo, vectorizador, respuestas = cargar()
assert set(TEMA_DE) | SOCIALES | {"fuera_de_tema"} == set(modelo.classes_), \
    "CATEGORIAS no cubre exactamente las intenciones del modelo"

st.session_state.setdefault("categoria", "todos")
st.session_state.setdefault("idioma", "auto")
st.session_state.setdefault("pendiente", None)
st.session_state.setdefault("mensajes", [])

idioma = st.session_state.idioma
ui = "en" if idioma == "en" else "es"
if st.session_state.categoria not in CATEGORIAS:
    st.session_state.categoria = "todos"
categoria = st.session_state.categoria


def elegir_tema(clave):
    st.session_state.categoria = st.session_state[clave]

# Se crean en orden (conversación arriba, barra abajo) pero la barra se llena primero,
# para leer la pregunta antes de dibujar el historial. Mientras no haya conversación,
# el contenedor "inicio" centra el saludo; después, "conversacion" deja la barra abajo.
empezado = bool(st.session_state.mensajes or st.session_state.get("entrada")
                or st.session_state.pendiente)
zona_chat = st.container(key="conversacion" if empezado else "inicio")
barra = st.container(key="barra", horizontal=True, vertical_alignment="center", gap="small")
st.markdown(f'<p class="pie">{"Respuestas generadas con un modelo entrenado localmente con información de la UPQ." if ui == "es" else "Answers come from a model trained locally on UPQ information."}</p>',
            unsafe_allow_html=True)

with barra:
    with st.popover(nombre_tema(categoria, ui), icon=CATEGORIAS[categoria]["icono"]):
        st.caption("Tema" if ui == "es" else "Topic")
        # el radio usa una clave por idioma (sus etiquetas cambian con el idioma) y
        # copia la elección a "categoria" con on_change
        clave_tema = f"tema_{ui}"
        st.session_state[clave_tema] = categoria
        st.radio("Tema", options=list(CATEGORIAS), key=clave_tema, label_visibility="collapsed",
                 on_change=elegir_tema, args=(clave_tema,),
                 format_func=lambda c: f"{CATEGORIAS[c]['icono']} **{CATEGORIAS[c][ui]}**",
                 captions=[DETALLES.get(c, ("", ""))[ui == "en"] for c in CATEGORIAS])
        st.caption("Idioma / Language")
        st.radio("Idioma", options=list(IDIOMAS), key="idioma", horizontal=True,
                 format_func=IDIOMAS.get, label_visibility="collapsed")
    placeholder = (("Pregunta sobre la UPQ" if ui == "es" else "Ask about UPQ")
                   if categoria == "todos" else
                   (f"Pregunta sobre {nombre_tema(categoria, ui)}" if ui == "es"
                    else f"Ask about {nombre_tema(categoria, ui)}"))
    escrita = st.chat_input(placeholder, key="entrada")

pregunta = escrita or st.session_state.pendiente
st.session_state.pendiente = None

with zona_chat:
    if not empezado:
        saludo = "¿Qué quieres saber de la UPQ?" if ui == "es" else "What would you like to know about UPQ?"
        palabras = "".join(f'<span style="animation-delay:{120 + i * 70}ms">{html.escape(p)}&nbsp;</span>'
                           for i, p in enumerate(saludo.split()))
        sub = ("Admisión, becas, trámites, titulación y más. Elige un tema en la barra o pregunta de todo."
               if ui == "es" else
               "Admissions, scholarships, paperwork, graduation and more. Pick a topic in the bar or ask anything.")
        st.markdown(f'<div class="hola"><h2>{palabras}</h2><p>{sub}</p></div>', unsafe_allow_html=True)

    ultimo = len(st.session_state.mensajes) - 1
    for n, m in enumerate(st.session_state.mensajes):
        with st.chat_message(m["role"], avatar=AVATAR_BOT if m["role"] == "assistant" else None):
            st.markdown(md(m["content"]))
            if m.get("nota"):
                st.caption(m["nota"])
            if m.get("sugerido") and n == ultimo and not pregunta:
                destino = m["sugerido"]
                st.button(("Cambiar a " if ui == "es" else "Switch to ") + nombre_tema(destino, ui),
                          icon=CATEGORIAS[destino]["icono"], key=f"cambiar_{n}",
                          on_click=cambiar_tema, args=(destino, m["pregunta"]))

    if pregunta:
        if escrita:  # si viene del botón "Cambiar a ...", la pregunta ya está en el historial
            st.session_state.mensajes.append({"role": "user", "content": pregunta})
            with st.chat_message("user"):
                st.markdown(md(pregunta))
        with st.chat_message("assistant", avatar=AVATAR_BOT):
            pensando = st.empty()
            with pensando.container():
                mostrar_orbe(detectar_idioma(pregunta) if idioma == "auto" else idioma)
            inicio = time.time()
            # intención de la última respuesta, por si preguntan "¿de dónde sacaste esto?"
            anterior = next((m.get("intencion") for m in reversed(st.session_state.mensajes)
                             if m["role"] == "assistant"), None)
            texto, intencion, conf, sugerido = responder(pregunta, modelo, vectorizador,
                                                         respuestas, idioma, categoria, anterior)
            time.sleep(max(0.0, PAUSA_PENSANDO - (time.time() - inicio)))
            pensando.empty()
            st.write_stream(palabra_por_palabra(md(texto)))
            nota = (f"{'Tema' if ui == 'es' else 'Topic'}: {nombre_tema(categoria, ui)} · "
                    f"{'Intención' if ui == 'es' else 'Intent'}: {intencion} · "
                    f"{'confianza' if ui == 'es' else 'confidence'} {conf:.2f}")
            st.caption(nota)
            if sugerido:
                st.button(("Cambiar a " if ui == "es" else "Switch to ") + nombre_tema(sugerido, ui),
                          icon=CATEGORIAS[sugerido]["icono"], key=f"cambiar_{ultimo + 2}",
                          on_click=cambiar_tema, args=(sugerido, pregunta))
        st.session_state.mensajes.append({"role": "assistant", "content": texto, "nota": nota,
                                          "sugerido": sugerido, "pregunta": pregunta,
                                          "intencion": intencion})
