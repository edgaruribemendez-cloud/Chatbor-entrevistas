# Documentación breve del Chatbot para entrevistas


## Librerías a instalar por medio de linea de comando
pip install nltk scikit-learn

## Librerías a instalar en código
Se requiere ejecutar al menos una vez el código con estas instraucciones, se encuentran comentadas en el código fuente
Documentadas en README por seguimiento
EJEMPLO: nltk.download('libreria')
punkt
wordnet
omw-1.4

## Archvios necesarios para ejecución
Archivo Base (Chatbot.py)
Archivo intents.json que funciona como base de conocimiento


## NOTA
El archivo intents.json se debe de encontrar en la misma ruta en la que se encuentra el archivo Chatbot.py

## Cosas
Bag of Words: técnica de procesamiento natural, esta técnica realzia una matriz numérica, la cual indica la frecuencia de cuantas vecese se repite una palabra, si lo convertimos a df esta es su representación (Columnas representan palabras, filas representan el número de patrón en el intent, cada frase en el patron, se refiere a una fila )
   abierto  actitud  actualizarme  adaptarme  adapto  adiós  análisis  aplicaciones  aplicación  aportar  aprender  aprendo  automatización  backend  bajo  base  bien  buenas  buenos
0        0        0             0          0       0      0         0             0           0        0         0        0               0        0     0     0     0       0       0
1        0        0             0          0       0      0         0             0           0        0         0        0               0        0     0     0     0       0       1
2        0        0             0          0       0      0         0             0           0        0         0        0               0        0     0     0     0       0       0
3        0        0             0          0       0      0         0             0           0        0         0        0               0        0     0     0     0       0       0
4        0        0             0          0       0      0         0             0           0        0         0        0               0        0     0     0     0       1       0

Se sustituye tensorFlow por Pytorch, se dara uso con ResNet50

## Entrenamiento de imagenes
Al usar ResNet50 usa imageNet, la cual asigna pesos predeterminados

## Uso chat de imagenes cargando la imagen
Se requiere cargar una imagen desde consola, por lo cual se debe de indicar la ruta desde la misma consola, el formato de ejemplo se da con el inicio del chat

## Uso de evaluaciones respecto al modelo
La imagenes se tienen que cargar *manualmente* mediante la ruta base esto debido a la utilziación del modelo resNet, este va y compara contra su repositorio de imagenes y etiquetas, por lo que para testearlo se requiere indicar la categoriía a la cual pertenece o podría pertenecer en imagenet 
Ejemplo de uso: **imagen ruta_base+imagenes/test/categoríaImagenet/perro1.jpg | etiqueta imagenet**
Las etiquetas o categorías de imageNet se ecnuentran en el archivo json *imagenet_class_index*