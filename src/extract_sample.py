import json
import ijson
from pathlib import Path

RAW_DIR = Path("data_raw")
CLEAN_DIR = Path("data_clean")
CLEAN_DIR.mkdir(exist_ok=True)

NUM_ROUTES = 3  # Cuántas rutas queremos extraer

class CleanNaNStream:
    """Reemplaza ': NaN' por ': null' al vuelo mientras ijson lee el archivo."""
    def __init__(self, f):
        self.f = f
        self.tail = b""

    def read(self, n=-1):
        chunk = self.f.read(n)
        if not chunk:
            res = self.tail.replace(b": NaN", b": null")
            self.tail = b""
            return res
        data = self.tail + chunk
        # Guardamos los últimos 5 bytes por si ': NaN' queda partido entre dos bloques
        if len(data) > 5:
            out, self.tail = data[:-5], data[-5:]
        else:
            out, self.tail = b"", data
        return out.replace(b": NaN", b": null")

def extract_routes(file_path, target_ids):
    """Lee un JSON enorme en streaming y extrae solo las claves en target_ids."""
    extracted = {}
    with open(file_path, "rb") as f:
        for route_id, data in ijson.kvitems(CleanNaNStream(f), "", use_float=True):
            if route_id in target_ids:
                extracted[route_id] = data
                print(f"  -> Extraída {route_id} de {file_path.name}")
                if len(extracted) == len(target_ids):
                    break
    return extracted

def main():
    route_file = RAW_DIR / "model_apply_inputs" / "eval_route_data.json"
    pkg_file = RAW_DIR / "model_apply_inputs" / "eval_package_data.json"
    times_file = RAW_DIR / "model_apply_inputs" / "eval_travel_times.json"
    seq_file = RAW_DIR / "model_score_inputs" / "eval_actual_sequences.json"

    # 1. Seleccionar los primeros NUM_ROUTES IDs
    print(f"Buscando {NUM_ROUTES} rutas en {route_file.name}...")
    route_data = {}
    with open(route_file, "rb") as f:
        for route_id, data in ijson.kvitems(CleanNaNStream(f), "", use_float=True):
            route_data[route_id] = data
            if len(route_data) == NUM_ROUTES:
                break

    target_ids = set(route_data.keys())
    print(f"Rutas seleccionadas: {list(target_ids)}\n")

    # 2. Extraer el resto de archivos solo para esas rutas
    package_data = extract_routes(pkg_file, target_ids)
    actual_sequences = extract_routes(seq_file, target_ids)
    print("Leyendo travel_times (puede tardar unos segundos)...")
    travel_times = extract_routes(times_file, target_ids)

    # 3. Guardar todo limpio en data_clean/
    output = {
        "route_data": route_data,
        "package_data": package_data,
        "actual_sequences": actual_sequences,
        "travel_times": travel_times,
    }

    out_path = CLEAN_DIR / "sample_3_routes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f)

    print(f"\n¡Listo! Archivo guardado en {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    main()