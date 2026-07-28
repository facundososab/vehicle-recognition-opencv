# Vehicle recognition OpenCV — versión refinada

Esta versión parte del dataset liviano de carrocerías y corrige el problema que
apareció en la evaluación: muchos `SUV` terminaban como `pickup`.

## No hace falta otro dataset grande

Se mantiene el dataset:

```text
ademboukhris/cars-body-type-cropped
```

Mapeo:

```text
Sedan + Hatchback -> car
Pick-Up            -> pickup
SUV                -> suv
VAN                -> van
```

La mejora ahora viene de tres puntos:

1. entrenamiento en **dos fases** para reducir sobreajuste;
2. **hard examples propios** opcionales, sobre todo SUV/pickup desde atrás;
3. calibración de **thresholds por clase** con validation, para reducir falsos
   positivos de `pickup`.

## Flujo

```bash
python download_dataset.py --clean
python prepare_dataset.py --clean --max-per-class 1000
python train.py
python evaluate.py
python calibrate_thresholds.py
python export_onnx.py
python realtime.py --source ./videos/transito.mp4 --debug
```

## Entrenamiento en dos fases

### Fase 1

Se congela todo `model.features` y se entrena solo la cabeza durante 4 épocas.

### Fase 2

Se cargan los mejores pesos de fase 1, se descongelan solo los últimos 3
bloques y se hace fine-tuning con LR bajo. Hay early stopping por `val_loss`.

Esto evita modificar toda EfficientNet desde el primer batch de un dataset de
~2.800 imágenes de train.

## Hard examples propios (recomendado si el video sigue fallando)

No descargues otro dataset enorme. Tomá recortes reales de tu escenario y
organizalos así:

```text
data/custom/
├── train/
│   ├── car/
│   ├── pickup/
│   ├── suv/
│   └── van/
├── val/
│   ├── car/
│   ├── pickup/
│   ├── suv/
│   └── van/
└── test/
    ├── car/
    ├── pickup/
    ├── suv/
    └── van/
```

Luego repetí:

```bash
python prepare_dataset.py --clean --max-per-class 1000
python train.py
python evaluate.py
```

`prepare_dataset.py` conserva cada imagen custom en el split donde la pusiste;
no mezcla imágenes del mismo video entre train/test automáticamente.

Para tu error actual priorizá:

- SUV desde atrás y desde cámara elevada;
- pickups desde atrás;
- autos altos/crossovers que puedan parecer pickup;
- pickups sin caja muy visible desde el ángulo de cámara.

Con 150–300 recortes útiles por clase problemática ya vale la pena probar. No
uses decenas de frames consecutivos del mismo vehículo.

## Calibrar thresholds

Después de entrenar:

```bash
python calibrate_thresholds.py
```

Usa **validation, no test**, y genera:

```text
models/thresholds.json
```

`realtime.py` lo carga automáticamente. Como `pickup` tenía precision menor que
las demás clases, su threshold suele terminar siendo más exigente.

## Video

```bash
python realtime.py --source ./videos/transito.mp4 --debug
```

Controles:

- `Espacio`: pausar/reanudar
- `n`: siguiente frame
- `q`: salir

YOLO sigue resolviendo `bus`, `motorcycle` y normalmente `truck`. EfficientNet
se concentra en:

```text
car / pickup / suv / van
```
