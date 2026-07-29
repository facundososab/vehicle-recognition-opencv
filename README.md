# Clasificador de tipos de vehículos con MIO-TCD

Pipeline para macOS Apple Silicon:

1. **MIO-TCD Classification** aporta recortes reales provenientes de cámaras de tráfico.
2. **EfficientNet-B0** se entrena por transfer learning para clasificar el tipo de vehículo.
3. **YOLO26n** localiza vehículos en cada frame del video.
4. **OpenCV** clasifica cada recorte con el modelo ONNX y dibuja el resultado.

## Clases finales

- bus
- car
- motorcycle
- pickup
- truck
- van

Mapeo desde MIO-TCD:

- Bus -> bus
- Car -> car
- Motorcycle -> motorcycle
- Pickup truck -> pickup
- Work van -> van
- Single unit truck + Articulated truck -> truck

## 1. Crear entorno

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## 2. Descargar MIO-TCD Classification

```bash
python download_dataset.py
```

El script descarga el TAR oficial, lo extrae dentro de:

```text
data/raw/
```

y elimina el TAR una vez terminada la extracción para no ocupar espacio doble.

Si ya descargaste el TAR manualmente:

```bash
python download_dataset.py --archive ~/Downloads/MIO-TCD-Classification.tar
```

> El dataset oficial completo es grande. Solo se necesita completo para preparar el subconjunto; el entrenamiento no usa las 648.959 imágenes salvo que explícitamente quites el límite.

## 3. Crear un subconjunto balanceado

Recomendado para la primera versión:

```bash
python prepare_dataset.py --clean --max-per-class 1200
```

Esto deja como máximo 1.200 imágenes por clase, unas 7.200 en total.

El script intenta respetar el split oficial `train/test` de MIO-TCD cuando está disponible. `validation` se obtiene de `train` si el dataset no trae uno separado.

Genera:

```text
data/processed/
├── train/
│   ├── bus/
│   ├── car/
│   ├── motorcycle/
│   ├── pickup/
│   ├── truck/
│   └── van/
├── val/
└── test/
```

Por defecto usa **hard links** cuando es posible, para no duplicar físicamente las imágenes entre `raw` y `processed`.

Si preferís copias independientes:

```bash
python prepare_dataset.py --clean --max-per-class 1200 --copy
```

Después de verificar que `data/processed/` funciona, podés eliminar `data/raw/` para liberar espacio. Los hard links dentro de `processed` siguen siendo válidos aunque borres los nombres originales de `raw`.

## 4. Entrenar

```bash
python train.py
```

El modelo usa EfficientNet-B0 preentrenada en ImageNet y aprovecha `mps` automáticamente en Apple Silicon.

Checkpoint:

```text
models/vehicle_classifier_best.pt
```

## 5. Evaluar

```bash
python evaluate.py
```

Revisá especialmente confusiones entre:

- car vs pickup
- pickup vs truck
- car vs van
- van vs truck

## 6. Exportar a ONNX

```bash
python export_onnx.py
```

Genera:

```text
models/vehicle_classifier.onnx
models/classes.json
```

## 7. Video en tiempo real

Webcam:

```bash
python realtime.py --source 0
```

Video:

```bash
python realtime.py --source ./videos/transito.mp4
```

YOLO26n detecta inicialmente las clases gruesas de COCO (`car`, `truck`, `bus`, `motorcycle`). El clasificador entrenado con MIO-TCD refina el recorte a una de las seis clases del proyecto.

Salir con `q`.

## Flujo recomendado en una MacBook M1 Pro de 16 GB

Primera prueba:

```bash
python prepare_dataset.py --clean --max-per-class 500
python train.py
```

Modelo principal:

```bash
python prepare_dataset.py --clean --max-per-class 1200
python train.py
python evaluate.py
python export_onnx.py
python realtime.py --source 0
```

No hace falta cargar todas las imágenes en RAM: PyTorch las lee por batches (`BATCH_SIZE=16`).

## Dataset

MIO-TCD fue creado con imágenes capturadas por cámaras de tráfico en Canadá y Estados Unidos, en distintos momentos del día y del año. El conjunto de clasificación contiene 648.959 recortes distribuidos en 11 categorías.

Licencia del dataset: CC BY-NC-SA 4.0. Si se utiliza en un trabajo académico, citar el paper oficial de MIO-TCD.

# Cambio de entrenamiento: MIO-TCD + BMD-45

## Por qué

El modelo anterior usa `car` de MIO-TCD. Esa clase es gruesa y puede contener
sedanes, hatchbacks, crossovers y SUVs. Si queremos predecir `SUV` explícitamente,
no conviene mantener esos ejemplos como `car`, porque introducirían etiquetas
contradictorias.

## Clases finales

- bus
- car
- motorcycle
- pickup
- suv
- truck
- van

## Fuentes usadas

- `car`: BMD-45 (`Hatchback` + `Sedan`)
- `suv`: BMD-45 (`SUV`)
- `pickup`: MIO-TCD (`Pickup truck`)
- `van`: MIO-TCD (`Work van`) + BMD-45 (`Van`)
- `truck`: MIO-TCD (`Single unit truck` + `Articulated truck`)
- `bus`: MIO-TCD (`Bus`)
- `motorcycle`: MIO-TCD (`Motorcycle`)

MIO-TCD `Car` se excluye intencionalmente.

## 1. Instalar dependencia nueva

```bash
python -m pip install -r requirements.txt
```

## 2. Mantener MIO-TCD

No borres `data/raw/` si ahí ya tenés MIO-TCD.

## 3. Extraer un subset de BMD-45 por streaming

No se descarga BMD-45 completo. Sólo se leen ejemplos progresivamente y se
conservan los crops necesarios.

```bash
python download_bmd45.py --clean --train-per-class 1000 --test-per-class 200
```

Genera aproximadamente:

```text
data/bmd45_crops/
  train/
    car/
    suv/
    van/
  test/
    car/
    suv/
    van/
```

## 4. Generar dataset combinado

```bash
python prepare_dataset.py --clean --max-per-class 1200
```

El resultado queda en `data/processed/` con las 7 clases.

## 5. Reentrenar y exportar

```bash
python train.py
python evaluate.py
python export_onnx.py
```

El ONNX viejo no sirve porque tenía 6 salidas. El nuevo debe tener 7 y contener
`suv` en `models/classes.json`.

## 6. Probar video

```bash
python realtime.py --source ./videos/transito.mp4 --debug
```

Controles:

- espacio: pausar/reanudar
- `n`: avanzar un frame cuando está pausado
- `q`: salir

## Hard examples propios (recomendado)

Después del primer entrenamiento mixto, guardá ejemplos reales de la cámara que
vas a usar, sobre todo traseras de SUV, pickup, van y auto.

```text
data/custom/
  train/
    car/
    suv/
    pickup/
    van/
  test/
    car/
    suv/
    pickup/
    van/
```

Volvé a ejecutar `prepare_dataset.py` y reentrená. No uses frames consecutivos
del mismo vehículo en train y test.
