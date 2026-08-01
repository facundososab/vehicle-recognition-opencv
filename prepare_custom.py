import argparse
import os
import random
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

from config import CUSTOM_RAW_DIR, CUSTOM_DIR, FINE_CLASSES, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED

@dataclass
class Track:
    name: str
    class_name: str
    images: List[Path] = field(default_factory=list)

def link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> None:
    """Crea un hard link del archivo o lo copia como alternativa."""
    if dst.exists():
        return
    if force_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def verify_no_leakage(train_tracks: List[Track], val_tracks: List[Track], test_tracks: List[Track]) -> bool:
    """Verifica que ningún track aparezca en múltiples splits."""
    train_names = {t.name for t in train_tracks}
    val_names = {t.name for t in val_tracks}
    test_names = {t.name for t in test_tracks}
    
    intersect_train_val = train_names.intersection(val_names)
    intersect_train_test = train_names.intersection(test_names)
    intersect_val_test = val_names.intersection(test_names)
    
    return not (intersect_train_val or intersect_train_test or intersect_val_test)

def main():
    parser = argparse.ArgumentParser(description="Prepara el dataset personalizado dividiendo por vehículo (track).")
    parser.add_argument("--input-dir", type=Path, default=CUSTOM_RAW_DIR, help="Directorio de entrada (default: CUSTOM_RAW_DIR)")
    parser.add_argument("--output-dir", type=Path, default=CUSTOM_DIR, help="Directorio de salida (default: CUSTOM_DIR)")
    parser.add_argument("--clean", action="store_true", help="Eliminar el directorio de salida antes de regenerar")
    parser.add_argument("--copy", action="store_true", help="Forzar la copia de archivos en lugar de usar hard links")
    args = parser.parse_args()

    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    force_copy: bool = args.copy

    if args.clean and output_dir.exists():
        print(f"Eliminando directorio de salida: {output_dir}")
        shutil.rmtree(output_dir)

    random.seed(SEED)
    
    # Extensiones de imagen soportadas
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    
    tracks_by_class: Dict[str, List[Track]] = {c: [] for c in FINE_CLASSES}
    total_images_by_class: Dict[str, int] = {c: 0 for c in FINE_CLASSES}

    # 1. Descubrimiento de datos
    if not input_dir.exists():
        print(f"Error: El directorio de entrada {input_dir} no existe.")
        return

    print("Descubriendo tracks e imágenes...")
    for class_name in FINE_CLASSES:
        class_dir = input_dir / class_name
        if not class_dir.exists():
            continue
            
        for track_dir in class_dir.iterdir():
            if not track_dir.is_dir():
                continue
                
            track_name = track_dir.name
            images = [p for p in track_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_extensions]
            
            if images:
                tracks_by_class[class_name].append(Track(name=track_name, class_name=class_name, images=images))
                total_images_by_class[class_name] += len(images)
                
    # 2. División y copiado/enlazado
    print(f"\nProcesando y dividiendo tracks (Semilla: {SEED})...")
    
    all_pass = True
    
    for class_name, tracks in tracks_by_class.items():
        if len(tracks) < 3:
            print(f"Advertencia: La clase '{class_name}' tiene menos de 3 tracks ({len(tracks)}). La división puede no ser correcta.")
            
        # Mezclar tracks
        random.shuffle(tracks)
        
        num_tracks = len(tracks)
        num_train = int(num_tracks * TRAIN_RATIO)
        num_val = int(num_tracks * VAL_RATIO)
        
        # En caso de pocos tracks, asegurar al menos 1 para val y test si es posible
        if num_tracks >= 3:
            if num_train == 0: num_train = 1
            if num_val == 0: num_val = 1
            if num_tracks - num_train - num_val == 0:
                num_train = max(1, num_train - 1)
                
        train_tracks = tracks[:num_train]
        val_tracks = tracks[num_train:num_train + num_val]
        test_tracks = tracks[num_train + num_val:]
        
        # Verificación de filtración de datos (leakage)
        if not verify_no_leakage(train_tracks, val_tracks, test_tracks):
            print(f"¡ERROR DE FILTRACIÓN! Hay tracks cruzados en los splits de la clase {class_name}.")
            all_pass = False
            
        # Función auxiliar para guardar imágenes
        def save_split(split_name: str, split_tracks: List[Track]):
            split_dir = output_dir / split_name / class_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            img_count = 0
            for track in split_tracks:
                for img_path in track.images:
                    dst_name = f"{track.name}_{img_path.name}"
                    dst_path = split_dir / dst_name
                    link_or_copy(img_path, dst_path, force_copy)
                    img_count += 1
            return img_count
            
        train_imgs = save_split("train", train_tracks)
        val_imgs = save_split("val", val_tracks)
        test_imgs = save_split("test", test_tracks)
        
        # Estadísticas
        print(f"\nClase: {class_name}")
        print(f"  Tracks totales: {num_tracks}")
        print(f"  Imágenes totales: {total_images_by_class[class_name]}")
        print(f"  Train: {len(train_tracks)} tracks ({train_imgs} imgs)")
        print(f"  Val:   {len(val_tracks)} tracks ({val_imgs} imgs)")
        print(f"  Test:  {len(test_tracks)} tracks ({test_imgs} imgs)")

    print(f"\nVerificación de filtración de datos: {'PASS (Sin filtración)' if all_pass else 'FAIL (Filtración detectada)'}")
    print(f"Directorio de salida: {output_dir}")

if __name__ == '__main__':
    main()
