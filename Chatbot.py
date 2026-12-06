import json
import random
import nltk
import pathlib
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision.models import ResNet50_Weights, resnet50

from nltk.stem import WordNetLemmatizer
##from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
##from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from torch.utils.data import DataLoader
from torchvision import datasets

st.set_page_config(page_title="Chatbot de entrevistas", page_icon="💬")



rutaBase = pathlib.Path(__file__).resolve()
lemmatizer = WordNetLemmatizer()

def asegurar_recurso_nltk(recurso, ruta):
    try:
        nltk.data.find(ruta)
    except LookupError:
        if not nltk.download(recurso, quiet=True):
            raise RuntimeError(
                f"No se pudo descargar el recurso de NLTK '{recurso}'."
            )


def limpiar_y_procesar(texto):
    # Tokenización(dividir en palabras) y pasar a minúsculas
    tokens = nltk.word_tokenize(texto.lower())
    # Lematizar (reducir la palabra a su raíz, ej: "corriendo" -> "correr")
    tokensLimpios = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum()]
    #print(tokensLimpios)  
    return " ".join(tokensLimpios)

@st.cache_resource
def cargar_modelos():
    asegurar_recurso_nltk("punkt", "tokenizers/punkt")
    asegurar_recurso_nltk("punkt_tab", "tokenizers/punkt_tab")
    asegurar_recurso_nltk("wordnet", "corpora/wordnet")
    asegurar_recurso_nltk("omw-1.4", "corpora/omw-1.4")
    with open(rutaBase.parent / "intents.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = []
    labels = []
    respuesta_dict = {}

    for intent in data["intents"]:
        tag = intent["tag"]
        respuesta_dict[tag] = intent["responses"]
        for pattern in intent["patterns"]:
            texto_procesado = limpiar_y_procesar(pattern)
            texts.append(texto_procesado)
            labels.append(tag)
#Vectorización y entrenamiento del modelo
    vectorizador = CountVectorizer()
    X = vectorizador.fit_transform(texts)
    model = MultinomialNB()
    model.fit(X, labels)
    muestra = pd.DataFrame(
        X.toarray(), columns=vectorizador.get_feature_names_out()
    )

    pesos = ResNet50_Weights.DEFAULT
    modelo_imagen = resnet50(weights=pesos)
    modelo_imagen.eval()
    transformar_imagen = pesos.transforms()
    categorias_imagen = pesos.meta["categories"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo_imagen.to(dispositivo)

    return (
        vectorizador,
        model,
        respuesta_dict,
        muestra,
        modelo_imagen,
        transformar_imagen,
        categorias_imagen,
        dispositivo,
    )


(
    vectorizador,
    model,
    respuestaDict,
    muestra,
    modelo_imagen,
    transformar_imagen,
    categorias_imagen,
    dispositivo,
) = cargar_modelos()

#Entrevista
def registrar_salida(tipo, contenido, canal="chat"):
    clave = f"salidas_{canal}"
    if clave not in st.session_state:
        st.session_state[clave] = []
    st.session_state[clave].append((tipo, contenido))


def procesar_entrada(user_input, archivo_imagen=None, etiqueta_imagen=None):
    evaluacion = st.session_state.evaluacion

    if user_input.lower().startswith("imagen "):
        st.session_state.salidas_imagen = []
        if archivo_imagen is None:
            partes = user_input[len("imagen "):].split("|", 1)
            text_ruta = partes[0].strip().strip("\"'")
            ruta = pathlib.Path(text_ruta).expanduser()
            ubicacion_imagen = str(ruta)
        else:
            partes = [archivo_imagen.name]
            if etiqueta_imagen and etiqueta_imagen.strip():
                partes.append(etiqueta_imagen.strip())
            ruta = archivo_imagen
            ubicacion_imagen = archivo_imagen.name

        registrar_salida( str(partes), "imagen")
        registrar_salida(
            
            f"Bot: Procesando la imagen en {ubicacion_imagen}...",
            "imagen",
        )

        try:
            if archivo_imagen is not None:
                archivo_imagen.seek(0)
            categoria, confianza = clasificar_imagen(ruta)
        except FileNotFoundError:
            registrar_salida("texto", "Bot: No encontré ese archivo.", "imagen")
        except UnidentifiedImageError:
            registrar_salida(
                "texto", "Bot: No pude abrir el archivo como imagen.", "imagen"
            )
        else:
            registrar_salida(
                "texto",
                f"Bot: La imagen parece mostrar {categoria} "
                f"(confianza: {confianza:.1%}).",
                "imagen",
            )

            if len(partes) == 2:
                etiqueta_real = partes[1].strip().casefold()
                etiquetas_predichas = [
                    etiqueta.strip().casefold()
                    for etiqueta in categoria.split(",")
                ]

                evaluacion["total_evaluados"] += 1
                total_evaluados = evaluacion["total_evaluados"]
                total_por_clase = evaluacion["total_por_clase"]
                aciertos_por_clase = evaluacion["aciertos_por_clase"]
                predicciones_por_clase = evaluacion["predicciones_por_clase"]
                etiquetas_reales = evaluacion["etiquetas_reales"]
                etiquetas_predichas_cm = evaluacion["etiquetas_predichas_cm"]
                total_por_clase[etiqueta_real] = (
                    total_por_clase.get(etiqueta_real, 0) + 1
                )
                registrar_salida(
                    "texto", f"Etiqueta real: {etiquetas_predichas}", "imagen"
                )
                predicciones_por_clase[etiquetas_predichas[0]] = (
                    predicciones_por_clase.get(etiquetas_predichas[0], 0) + 1
                )
                es_acierto = etiqueta_real in etiquetas_predichas

                if es_acierto:
                    evaluacion["aciertos_usuario"] += 1
                    aciertos_por_clase[etiqueta_real] = (
                        aciertos_por_clase.get(etiqueta_real, 0) + 1
                    )

                aciertos_usuario = evaluacion["aciertos_usuario"]
                accuracy = aciertos_usuario / total_evaluados
                tp = aciertos_por_clase.get(etiqueta_real, 0)
                total_predicha = predicciones_por_clase.get(etiqueta_real, 0)
                precision_clase = (
                    tp
                    / total_predicha if total_predicha else 0.0
                )
                recall_clase = (
                    tp
                    / total_por_clase[etiqueta_real]
                )
                suma = precision_clase + recall_clase
                f1_clase = (
                    2 * precision_clase * recall_clase / suma
                    if suma else 0.0
                )
                etiqueta_real_cm = partes[1].strip().casefold().replace("_", " ")
                etiqueta_predicha_cm = categoria.strip().casefold().replace("_", " ")

                etiquetas_reales.append(etiqueta_real_cm)
                etiquetas_predichas_cm.append(etiqueta_predicha_cm)

                matriz = pd.crosstab(
                    pd.Series(etiquetas_reales, name="Real"),
                    pd.Series(etiquetas_predichas_cm, name="Predicha"),
                )

                registrar_salida(
                    "texto", "\nMatriz de confusión acumulada:", "imagen"
                )
                registrar_salida("tabla", matriz, "imagen")
                registrar_salida("texto","MÉTRICAS DE EVALUACIÓN", "imagen")
                registrar_salida(
                    "texto",
                    f"Precisión de {etiqueta_real}: {precision_clase:.2%}",
                    "imagen",
                )
                registrar_salida(
                    "texto",
                    f"Accuracy: {accuracy:.2%} "
                    f"({aciertos_usuario}/{total_evaluados})",
                    "imagen",
                )
                registrar_salida(
                    "texto",
                    f"Recall de {etiqueta_real}: {recall_clase:.2%} "
                    f"({aciertos_por_clase.get(etiqueta_real, 0)}"
                    f"/{total_por_clase[etiqueta_real]})",
                    "imagen",
                )
                registrar_salida(
                    "texto",
                    f"F1-score de {etiqueta_real}: {f1_clase:.2%}",
                    "imagen",
                )

        return

    procesar_mensaje_chat(user_input)


def procesar_mensaje_chat(user_input):
    st.session_state.salidas_chat = []
    
    #registrar_salida(
       # "texto",
      #  "Bot: ¡Hola! Bienvenido al simulador de entrevistas. "
     #   "¿Cómo te llamas y qué puesto buscas?",
    #)
    input_procesado = limpiar_y_procesar(user_input)
    X_test = vectorizador.transform([input_procesado])
    prediccion = model.predict(X_test)[0]
    respuesta = random.choice(respuestaDict[prediccion])
    registrar_salida("texto", f"\nBot: {respuesta}\n")


def iniciar_chat():
    st.title("Asistente para entrevistas de trabajo")
    st.caption(str(rutaBase.parent))

    if "evaluacion" not in st.session_state:
        st.session_state.evaluacion = {
            "aciertos_usuario": 0,
            "total_evaluados": 0,
            "total_por_clase": {},
            "aciertos_por_clase": {},
            "predicciones_por_clase": {},
            "etiquetas_reales": [],
            "etiquetas_predichas_cm": [],
        }

    pestaña_chat, pestaña_imagen = st.tabs(
        ["Chatbot", "Clasificador de imágenes"]
    )

    with pestaña_chat:
        st.subheader("Simulador de entrevistas")
        st.caption("Escribe tu nombre o una respuesta para continuar.")
        with st.form("entrada_chat"):
            user_input = st.text_input("Tu mensaje")
            enviado = st.form_submit_button("Enviar")

        if enviado:
            procesar_mensaje_chat(user_input.strip())

        for tipo, contenido in st.session_state.get("salidas_chat", []):
            st.write(contenido)

    with pestaña_imagen:
        st.subheader("Clasificador de imágenes")
        st.caption("Selecciona una imagen para obtener su clasificación.")
        with st.form("entrada_imagen"):
            archivo_imagen = st.file_uploader(
                "Selecciona una imagen",
                type=["png", "jpg", "jpeg"],
            )
            etiqueta_real = st.text_input(
                "Etiqueta real (opcional, para evaluar)",
                placeholder="Ejemplo: golden retriever",
            )
            clasificar = st.form_submit_button("Clasificar imagen")

        if clasificar:
            st.session_state.salidas_imagen = []
            if archivo_imagen is None:
                st.warning("Selecciona una imagen antes de clasificarla.")
            else:
                procesar_entrada("imagen ", archivo_imagen, etiqueta_real)

        for tipo, contenido in st.session_state.get("salidas_imagen", []):
            if tipo == "tabla":
                st.dataframe(contenido, use_container_width=True)
            else:
                st.write(contenido)

def clasificar_imagen(ruta):
    with Image.open(ruta) as imagen:
        entrada = transformar_imagen(imagen.convert("RGB")).unsqueeze(0).to(dispositivo)

    with torch.inference_mode():
        logits = modelo_imagen(entrada)
        probabilidades = torch.softmax(logits, dim=1)[0]
        indice = int(probabilidades.argmax())

    return categorias_imagen[indice], float(probabilidades[indice])




#Ejecucion del chatbot
if __name__ == "__main__":
    ##evaluar_accuracy()
    iniciar_chat()