# Vehicle recognition OpenCV — versión liviana

Esta versión simplifica el proyecto para evitar datasets enormes y atacar el
problema que apareció en video: SUVs/4x4 confundidos con `van`.

## Arquitectura

```text
video/cámara
    ↓
YOLO26n + tracking
    ├── bus        -> resultado directo
    ├── motorcycle -> resultado directo
    ├── truck      -> truck (con corrección fuerte opcional a pickup/van)
    └── car
          ↓
       EfficientNet-B0
          ↓
     car / suv / pickup / van
```

EfficientNet ya no aprende `bus`, `motorcycle` ni `truck`. Se especializa sólo
en las cuatro carrocerías que realmente son difíciles de separar.

## Dataset

Se usa **Car Body Types Images Dataset** de Kaggle:

```text
ademboukhris/cars-body-type-cropped
```

Tiene aproximadamente 7.000 imágenes, 1.000 por clase, y las clases originales:

- Convertible
- Coupe
- Hatchback
- Pick-Up
- SUV
- Sedan
- VAN

Para este proyecto:

```text
Sedan + Hatchback -> car
Pick-Up            -> pickup
SUV                -> suv
VAN                -> van
```

`Coupe` y `Convertible` se ignoran para que `car` represente mejor vehículos
comunes de calle. `prepare_dataset.py` deja las cuatro clases balanceadas.

## 1. Entorno

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## 2. Descargar dataset

```bash
python download_dataset.py --clean
```

La descarga se hace directamente a:

```text
data/raw/
```

No se usa la caché `~/.cache/kagglehub` porque el script pasa `output_dir`.

## 3. Preparar dataset

```bash
python prepare_dataset.py --clean --max-per-class 1000
```

Genera aproximadamente:

```text
data/processed/
├── train/
│   ├── car/
│   ├── pickup/
│   ├── suv/
│   └── van/
├── val/
└── test/
```

Con 1.000 por clase son ~4.000 imágenes en total:

- ~700 train por clase
- ~150 val por clase
- ~150 test por clase

Para una prueba rápida:

```bash
python prepare_dataset.py --clean --max-per-class 500
```

## 4. Entrenamiento

```bash
python train.py
```

Cambios respecto de la versión anterior:

- máximo 25 épocas, pero con **early stopping**;
- checkpoint elegido por **menor `val_loss`**, no por mayor accuracy;
- `label_smoothing=0.05`;
- `AdamW` con `weight_decay=1e-3`;
- `ReduceLROnPlateau` baja el learning rate cuando `val_loss` se estanca;
- dropout de EfficientNet aumentado a 0.35;
- augmentations moderadas para ángulo/perspectiva/iluminación;
- gradient clipping.

El entrenamiento puede terminar bastante antes de 25 épocas si validation deja
de mejorar.

Checkpoint:

```text
models/vehicle_classifier_best.pt
```

## 5. Evaluar

```bash
python evaluate.py
```

La matriz importante ahora es sólo:

```text
car / suv / pickup / van
```

Especialmente:

- car <-> suv
- suv <-> van
- suv <-> pickup
- pickup <-> van

## 6. Exportar a ONNX

```bash
python export_onnx.py
```

Genera:

```text
models/vehicle_classifier.onnx
models/classes.json
```

`classes.json` debe contener exactamente las cuatro clases finas.

## 7. Video

```bash
python realtime.py --source ./videos/transito.mp4 --debug
```

Webcam:

```bash
python realtime.py --source 0 --debug
```

Controles:

- `Espacio`: pausar/reanudar
- `n`: siguiente frame mientras está pausado
- `q`: salir

La inferencia fina se ejecuta en batch para todos los `car/truck` del frame, en
vez de hacer una llamada ONNX por vehículo.

## Qué hacer si sigue fallando desde atrás

Este dataset es liviano y sirve para enseñar explícitamente SUV vs car vs pickup
vs van, pero no es un dataset CCTV especializado. Si el video real sigue
fallando por el ángulo trasero/elevado, el siguiente paso no es descargar otro
dataset gigante: agregá 100–300 recortes reales de tu escenario por clase
problemática y hacé fine-tuning.

Prioridad:

```text
SUV desde atrás
car desde atrás
pickup desde atrás
van desde atrás
```

No uses muchos frames consecutivos del mismo vehículo como si fueran ejemplos
independientes, y no pongas el mismo vehículo/video en train y test.
