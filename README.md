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

## 8. Evaluar crops reales

El pipeline de video clasifica en dos niveles:

- **Coarse (detector)**: los crops con lado menor entre `VIDEO_MIN_CROP_SIZE` y
  `VIDEO_CLASSIFY_MIN_SIZE` se etiquetan directo con lo que dijo YOLO
  (`car`/`truck`), sin pasar por EfficientNet. Esto evita pedirle al
  clasificador fino que adivine sobre recortes minúsculos.
- **Fine (EfficientNet)**: solo los crops con lado menor `>= VIDEO_CLASSIFY_MIN_SIZE`
  se clasifican con el ONNX. Invariante: `VIDEO_CLASSIFY_MIN_SIZE > VIDEO_MIN_CROP_SIZE`.
  Seteando `VIDEO_CLASSIFY_MIN_SIZE = 0` se vuelve al comportamiento anterior
  (todo pasa por fine).

Para medir la calidad de las predicciones del pipeline sobre recortes reales
(sin andar a mano con el video), primero etiquetá crops reales de tus videos:

```bash
python extract_crops.py --source videos/video_prueba.mp4
python extract_crops.py --source videos/buenos-aires.webm
```

Cada crop se etiqueta interactivamente (`c`: car, `s`: suv, `p`: pickup,
`v`: van, `x`: skip, `q`: salir; `Enter`/`Espacio` acepta la sugerencia del
clasificador con `--assist`). Apuntá a ~100-300 crops por clase y dejá que
queden crops chicos (lado menor en `[VIDEO_MIN_CROP_SIZE, VIDEO_CLASSIFY_MIN_SIZE)`)
para poder medir el tier coarse. Los labels quedan en
`data/custom_raw/<clase>/`.

```bash
python evaluate_realtime_crops.py --data-dir ./data/custom_raw
```

- `--data-dir` debe contener subcarpetas por clase fina (`car/`, `pickup/`,
  `suv/`, `van/`) con los `.jpg` etiquetados de tu escenario. Las clases
  `bus`/`truck`/`motorcycle` las resuelve YOLO, no el clasificador fino.
- Reporta distribución por tier (coarse vs fine), matriz de confusión,
  classification report, histogramas de confianza/margen y barrrido de umbrales.
- Comparar dos configuraciones de umbrales: `--conf-a`/`--margin-a`/`--early-a`
  (set A) contra `--conf-b`/`--margin-b`/`--early-b` (set B) — por ejemplo los
  valores viejos vs los nuevos — y ver el before/after lado a lado.
- `--sweep` barre combinaciones de confianza × margen y muestra la tasa de
  aceptación temprana, para elegir el punto de operación.

### Recalibrar los umbrales

1. Corré `python evaluate_realtime_crops.py --data-dir ./data/custom_raw --sweep`.
2. Elegí el punto de operación que cumpla: unknown en `>= VIDEO_CLASSIFY_MIN_SIZE`
   `< 30%`, early pass `>= 25%`, y accuracy clasificada `>=` la de las gates actuales.
3. Escribí los valores elegidos en `config.py` (`VIDEO_CLASSIFIER_CONF`,
   `VIDEO_CLASS_MARGIN`, `VIDEO_EARLY_CONF`) con un comentario citando el
   comando del sweep y la fecha.

Los umbrales actuales están calibrados con datos etiquetados reales
(2026-08-03, sweep sobre 224 crops de `data/custom_raw`):
`VIDEO_CLASSIFIER_CONF=0.50`, `VIDEO_CLASS_MARGIN=0.15`, `VIDEO_EARLY_CONF=0.80`
(unknown 17.3%, early pass 29.6% en `>= 80px`).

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
