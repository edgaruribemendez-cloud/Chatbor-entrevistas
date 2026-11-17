import json
import random
import nltk
import pathlib
import pandas as pd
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

#nltk.download('punkt')
#nltk.download('wordnet')
#nltk.download('omw-1.4')

lemmatizer = WordNetLemmatizer()

#Carga base de conocimiento
rutaBase =pathlib.Path(__file__).resolve()
print(rutaBase.parent) 
with open(rutaBase.parent / 'intents.json', 'r', encoding='utf-8') as f:
    data = json.load(f)


def limpiar_y_procesar(texto):
    # Tokenización(dividir en palabras) y pasar a minúsculas
    tokens = nltk.word_tokenize(texto.lower())
    # Lematizar (reducir la palabra a su raíz, ej: "corriendo" -> "correr")
    tokensLimpios = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum()]
    #print(tokensLimpios)  
    return " ".join(tokensLimpios)

#Prepara datos para entrenamiento
texts = []
labels = []
respuestaDict = {}

for intent in data['intents']:
    tag = intent['tag']
    respuestaDict[tag] = intent['responses']
    for pattern in intent['patterns']:
        
        texto_procesado = limpiar_y_procesar(pattern)
        texts.append(texto_procesado)
        labels.append(tag)

#Vectorización y entrenamiento del modelo
vectorizador = CountVectorizer()
X = vectorizador.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)
muestra = pd.DataFrame(X.toarray(), columns=vectorizador.get_feature_names_out())
#print(muestra.head())
pesos = ResNet50_Weights.DEFAULT
modelo_imagen = resnet50(weights=pesos)
modelo_imagen.eval()
transformar_imagen = pesos.transforms()
categorias_imagen = pesos.meta["categories"]
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo_imagen.to(dispositivo)

#Entrevista
def iniciar_chat():
    
    print("Si deseas que el bot procese una imagen, escribe 'imagen' seguido de la ruta del archivo de imagen. Ejemplo: imagen 'ruta/a/tu/imagen.jpg' | categoría_imageNet\n" \
    "Si deseas usar el chatbot de entrevistas, introduce tu nombre .\n" \
    "Si deseas salir, teclcea 'salir'" )

    aciertos_usuario = 0
    total_evaluados = 0
    total_por_clase = {}
    aciertos_por_clase = {}
    predicciones_por_clase = {}
    etiquetas_reales = []
    etiquetas_predichas_cm = []
    
    while True:
        user_input = input("Tú: ").strip()
        
        if user_input.lower().startswith("imagen "):
            partes = user_input[len("imagen "):].split("|", 1)
            text_ruta = partes[0].strip().strip("\"'")
            ruta = pathlib.Path(text_ruta).expanduser()
            print(partes)
            print(f"Bot: Procesando la imagen en {ruta}...")
            
            try:
                categoria, confianza = clasificar_imagen(ruta)
            except FileNotFoundError:
                print("Bot: No encontré ese archivo.")
            except UnidentifiedImageError:
                print("Bot: No pude abrir el archivo como imagen.")
            else:
                print(f"Bot: La imagen parece mostrar {categoria} "
                    f"(confianza: {confianza:.1%}).")

                if len(partes) == 2:
                    etiqueta_real = partes[1].strip().casefold()
                    etiquetas_predichas = [
                        etiqueta.strip().casefold()
                        for etiqueta in categoria.split(",")
                    ]

                    total_evaluados += 1
                    total_por_clase[etiqueta_real] = (
                        total_por_clase.get(etiqueta_real, 0) + 1
                    )
                    print(f"Etiqueta real: {etiquetas_predichas}")
                    predicciones_por_clase[etiquetas_predichas[0]] = (
                        predicciones_por_clase.get(etiquetas_predichas[0], 0) + 1
                    )
                    es_acierto = etiqueta_real in etiquetas_predichas

                    if es_acierto:
                        aciertos_usuario += 1
                        aciertos_por_clase[etiqueta_real] = (
                            aciertos_por_clase.get(etiqueta_real, 0) + 1
                        )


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

                    print("\nMatriz de confusión acumulada:")
                    print(matriz)
                    print(f"Precisión de {etiqueta_real}: {precision_clase:.2%}")
                    print(
                        f"Accuracy: {accuracy:.2%} "
                        f"({aciertos_usuario}/{total_evaluados})"
                    )
                    print(
                        f"Recall de {etiqueta_real}: {recall_clase:.2%} "
                        f"({aciertos_por_clase.get(etiqueta_real, 0)}"
                        f"/{total_por_clase[etiqueta_real]})"
                    )
                    print(
                        f"F1-score de {etiqueta_real}: {f1_clase:.2%}"
                    )

            continue

        print("Bot: ¡Hola! Bienvenido al simulador de entrevistas. ¿Cómo te llamas y qué puesto buscas?")
        input_procesado = limpiar_y_procesar(user_input)
        
        
        X_test = vectorizador.transform([input_procesado])
        prediccion = model.predict(X_test)[0]
        
       
        respuesta = random.choice(respuestaDict[prediccion])
        print(f"\nBot: {respuesta}\n")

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