# Clasificador de tipos de vehículos

Pipeline de detección y clasificación de vehículos pensado para macOS con Apple Silicon.

El sistema utiliza dos modelos:

1. **YOLO nano preentrenado** para localizar vehículos en cada frame.
2. **EfficientNet-B0**, entrenada mediante transfer learning, para clasificar cada vehículo detectado.
3. **OpenCV** para leer video o cámara, ejecutar el clasificador exportado a ONNX y mostrar las detecciones en tiempo real.

## Clases

El clasificador reconoce las siguientes clases:

- bus
- hatchback
- motorcycle
- pickup
- sedan
- suv
- truck

## 1. Crear entorno

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

El proyecto utiliza PyTorch con soporte para `MPS` cuando está disponible, permitiendo aprovechar la GPU de Apple Silicon.

---

## 2. Descargar dataset

El proyecto utiliza el dataset:

`Vehicle Classification Dataset by iHasib`

La descarga se realiza automáticamente mediante KaggleHub.

```bash
python download_dataset.py
```

El script descarga el dataset y copia los archivos dentro de:

```text
data/raw/
```

No es necesario descargar ni descomprimir el dataset manualmente.

El dataset original contiene 10 clases. Para este proyecto se utilizan:

```text
Bike        -> motorcycle
Hatchback   -> hatchback
Sedan       -> sedan
SUV         -> suv
Pickup      -> pickup
Truck       -> truck
Bus         -> bus
```

Inicialmente se ignoran:

```text
Easy-Bike
CNG
MPV
```

Después de descargarlo, se recomienda revisar algunas imágenes de cada categoría para comprobar que las etiquetas sean adecuadas, especialmente:

- Bike / motorcycle
- Pickup
- Truck
- SUV

---

## 3. Preparar dataset

El dataset descargado se transforma automáticamente a la estructura necesaria para `torchvision.datasets.ImageFolder`.

Ejecutar:

```bash
python prepare_dataset.py --clean
```

El script realiza la separación en:

```text
70% entrenamiento
15% validación
15% test
```

y genera:

```text
data/processed/
├── train/
│   ├── bus/
│   ├── hatchback/
│   ├── motorcycle/
│   ├── pickup/
│   ├── sedan/
│   ├── suv/
│   └── truck/
│
├── val/
│   ├── ...
│
└── test/
    └── ...
```

### Limitar imágenes por clase

Opcionalmente se puede limitar la cantidad máxima de imágenes utilizadas por clase:

```bash
python prepare_dataset.py --clean --max-per-class 800
```

Esto puede resultar útil para reducir el tiempo de entrenamiento y evitar grandes diferencias entre clases.

Para una primera prueba se recomienda utilizar entre **400 y 800 imágenes por clase**.

---

## 4. Entrenar clasificador

Ejecutar:

```bash
python train.py
```

El modelo utilizado es **EfficientNet-B0 preentrenado en ImageNet**.

Se reemplaza su capa de clasificación final para reconocer las siete clases del proyecto y posteriormente se realiza transfer learning.

El entrenamiento utiliza automáticamente:

```text
MPS -> Apple Silicon
CUDA -> GPU NVIDIA
CPU -> fallback
```

El mejor modelo obtenido durante el entrenamiento se guarda en:

```text
models/vehicle_classifier_best.pt
```

---

## 5. Evaluar

Ejecutar:

```bash
python evaluate.py
```

La evaluación utiliza el conjunto `test` y calcula métricas como:

- accuracy
- precision
- recall
- F1-score
- matriz de confusión

Se recomienda revisar especialmente posibles confusiones entre:

```text
sedan     vs hatchback
SUV       vs pickup
pickup    vs truck
```

Estas categorías presentan características visuales similares y probablemente sean las más difíciles de distinguir.

---

## 6. Exportar a ONNX

Una vez entrenado el modelo:

```bash
python export_onnx.py
```

Se generan:

```text
models/vehicle_classifier.onnx
models/classes.json
```

El archivo `.onnx` permite ejecutar el clasificador directamente mediante OpenCV DNN, sin necesidad de utilizar PyTorch durante la inferencia.

---

## 7. Clasificación sobre video

El sistema combina:

```text
Video
  ↓
OpenCV
  ↓
YOLO
  ↓
Detección del vehículo
  ↓
Recorte de la imagen
  ↓
EfficientNet-B0
  ↓
Tipo de vehículo
```

YOLO se utiliza únicamente para localizar vehículos.

El clasificador EfficientNet-B0 entrenado en este proyecto determina posteriormente si el vehículo es:

```text
bus
hatchback
motorcycle
pickup
sedan
suv
truck
```

### Webcam

```bash
python realtime.py --source 0
```

### Archivo de video

```bash
python realtime.py --source ./videos/transito.mp4
```

Presionar:

```text
q
```

para cerrar la aplicación.

---

## Flujo completo

La primera ejecución del proyecto puede hacerse con:

```bash
python download_dataset.py

python prepare_dataset.py --clean --max-per-class 800

python train.py

python evaluate.py

python export_onnx.py

python realtime.py --source 0
```

---

## Estructura esperada

```text
vehicle_classifier_project/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── videos/
│
├── download_dataset.py
├── prepare_dataset.py
├── data.py
├── model.py
├── train.py
├── evaluate.py
├── export_onnx.py
├── realtime.py
├── config.py
├── requirements.txt
└── README.md
```

---

## Recomendaciones para las imágenes

No es necesario comenzar buscando imágenes manualmente.

Primero se recomienda entrenar y evaluar el modelo utilizando únicamente el dataset existente.

Después del primer entrenamiento, se puede probar el modelo sobre videos similares al escenario real donde se utilizará el sistema.

Si determinadas clases tienen bajo rendimiento, se pueden incorporar imágenes propias.

Por ejemplo:

```text
SUV       -> agregar imágenes de SUV
Pickup    -> agregar imágenes de pickups
Truck     -> agregar imágenes de camiones
```

Es preferible conseguir imágenes variadas en:

- modelo de vehículo
- color
- ángulo
- distancia
- iluminación
- fondo
- resolución

antes que agregar muchas imágenes casi idénticas.

### Evitar frames repetidos

Si se extraen imágenes desde videos, no utilizar muchos frames consecutivos del mismo vehículo.

Por ejemplo, es mejor tener:

```text
100 vehículos diferentes
```

que:

```text
100 frames del mismo vehículo
```

Los frames consecutivos contienen prácticamente la misma información y pueden provocar que el modelo memorice los datos.

### Evitar fuga de datos

Si se utilizan videos propios, no colocar frames del mismo video tanto en entrenamiento como en test.

Lo recomendable es separar los videos completos:

```text
videos A, B, C -> train

video D        -> validation

video E        -> test
```

Esto permite evaluar mejor si el modelo realmente generaliza a situaciones que no vio durante el entrenamiento.

---

## Escala recomendada

Para una primera versión del proyecto, una escala razonable es:

```text
400 - 800 imágenes por clase
```

para un total aproximado de:

```text
2.800 - 5.600 imágenes
```

con siete categorías.

Esta cantidad permite realizar transfer learning con EfficientNet-B0 sin requerir un dataset excesivamente grande y mantiene el entrenamiento manejable en una MacBook con Apple Silicon.
