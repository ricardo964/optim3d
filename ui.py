import argparse
import contextlib
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

import main

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
PREVIEW_MAX_SIZE = (360, 240)
FRAME_PROGRESS_RE = re.compile(r"^frame\s+(\d+)/(-?\d+)\b")

# Especificación de parámetros sincronizada con el CLI de main.py:
# (grupo, clave_argparse, etiqueta, tipo, valor_por_defecto, ayuda)
PARAM_GROUPS = [
    (
        "Cámara y TSDF",
        [
            ("fov", "FOV horizontal (°)", float, 60.0, "Campo de visión horizontal en grados"),
            ("width", "Ancho de trabajo", int, 640, "Ancho de trabajo para la retroproyección"),
            ("step", "Paso de frames", int, 1, "Procesar uno de cada N frames (>= 1)"),
            ("voxel_size", "Voxel size", float, 0.01, "Tamaño de voxel del volumen TSDF"),
            ("sdf_trunc", "SDF trunc", float, 0.1, "Distancia de truncado del TSDF (~10 voxels)"),
            ("min_weight", "Peso mínimo", float, 3.0, "Peso TSDF mínimo para extraer superficie"),
        ],
    ),
    (
        "Profundidad",
        [
            ("max_depth", "Profundidad máx.", "optional_float", None, "Vacío = sin límite"),
            ("depth_percentile", "Percentil fondo", float, 95.0, "Recorta el fondo; 100 desactiva"),
            ("edge_threshold", "Umbral de bordes", float, 0.03, "Gradiente relativo máximo |∇z|/z; 0 desactiva"),
        ],
    ),
    (
        "Odometría y Loop Closure",
        [
            ("min_inliers", "Inliers mínimos", int, 40, "Inliers PnP mínimos por frame (>= 4)"),
            ("keyframe_inliers", "Inliers keyframe", int, 200, "Crea keyframe si bajan de este valor"),
            ("loop_candidates", "Candidatos loop", int, 5, "Keyframes cercanos probados como loop closure"),
            ("loop_inliers", "Inliers loop", int, 60, "Inliers PnP mínimos para loop closure (>= 4)"),
            ("loop_distance", "Distancia loop", float, 0.05, "Residuo de referencia para podar loop closures"),
            ("scale_decay", "Decaimiento escala", float, 0.05, "Fracción por frame hacia escala 1"),
        ],
    ),
    (
        "Postprocesado de malla",
        [
            ("min_component", "Componente mín.", float, 0.01, "Fracción mínima de triángulos; 0 desactiva"),
            ("smooth_iterations", "Suavizado Taubin", int, 10, "Iteraciones de suavizado; 0 desactiva"),
        ],
    ),
]


class _QueueWriter:
    """Redirige escrituras de stdout/stderr hacia una cola segura entre hilos."""

    def __init__(self, target_queue: queue.Queue) -> None:
        self._queue = target_queue

    def write(self, text: str) -> int:
        if text:
            self._queue.put(("log", text))
        return len(text)

    def flush(self) -> None:
        pass


def _bgr_to_photoimage(bgr: np.ndarray, max_size: tuple[int, int]) -> tk.PhotoImage:
    """Convierte un frame BGR a tk.PhotoImage usando PPM sin dependencias externas."""
    h, w = bgr.shape[:2]
    max_w, max_h = max_size
    scale = min(max_w / w, max_h / h, 1.0)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    if (new_w, new_h) != (w, h):
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    header = f"P6\n{new_w} {new_h}\n255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes())


class Optim3DApp:
    """Interfaz Tkinter sobre main.main para ejecutar reconstrucción 3D con parámetros."""

    def __init__(self, root: tk.Tk, initial_input: str = "") -> None:
        self.root = root
        self.root.title("Optim3D - Reconstrucción 3D")
        self.root.minsize(920, 680)

        self.input_var = tk.StringVar(value=initial_input)
        self.out_var = tk.StringVar(value="clouds")
        self.status_var = tk.StringVar(value="Listo")
        self.meta_var = tk.StringVar(value="Ningún archivo seleccionado")
        self.param_vars: dict[str, tk.StringVar] = {}
        self.param_specs = {
            key: (label, kind, default)
            for _, items in PARAM_GROUPS
            for key, label, kind, default, _ in items
        }

        self._preview_photo: tk.PhotoImage | None = None
        self._queue: queue.Queue = queue.Queue()
        self._running = False
        self._auto_adjusted_min_weight = False

        self._build_ui()
        self._reset_defaults()
        if initial_input:
            self._load_preview(initial_input)
        self.root.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        # Sección superior: entrada, salida y previsualización
        top = ttk.Frame(outer)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.columnconfigure(0, weight=1)

        io_frame = ttk.LabelFrame(top, text="Entrada y salida", padding=8)
        io_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        io_frame.columnconfigure(1, weight=1)

        ttk.Label(io_frame, text="Imagen / Video:").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(io_frame, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(io_frame, text="Examinar...", command=self._browse_input).grid(row=0, column=2, pady=3)

        ttk.Label(io_frame, text="Carpeta salida:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(io_frame, textvariable=self.out_var).grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(io_frame, text="Examinar...", command=self._browse_output).grid(row=1, column=2, pady=3)

        ttk.Label(io_frame, textvariable=self.meta_var, foreground="#555555").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )

        actions = ttk.Frame(io_frame)
        actions.grid(row=3, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self.run_btn = ttk.Button(actions, text="Ejecutar", command=self._start_run)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions, text="Restablecer valores", command=self._reset_defaults).pack(side=tk.LEFT, padx=(0, 6))
        self.view_map_btn = ttk.Button(
            actions, text="Ver map.ply", command=lambda: self._open_ply("map.ply"), state=tk.DISABLED
        )
        self.view_map_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.view_mesh_btn = ttk.Button(
            actions, text="Ver mesh.ply", command=lambda: self._open_ply("mesh.ply"), state=tk.DISABLED
        )
        self.view_mesh_btn.pack(side=tk.LEFT)

        preview_frame = ttk.LabelFrame(top, text="Vista previa", padding=6)
        preview_frame.grid(row=0, column=1, sticky="nsew")
        self.preview_label = ttk.Label(
            preview_frame, text="Sin vista previa", anchor=tk.CENTER, width=44
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # Sección central: grupos de parámetros en dos columnas
        params_frame = ttk.Frame(outer)
        params_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        params_frame.columnconfigure(0, weight=1)
        params_frame.columnconfigure(1, weight=1)

        for idx, (group_name, items) in enumerate(PARAM_GROUPS):
            col = idx % 2
            row = idx // 2
            lf = ttk.LabelFrame(params_frame, text=group_name, padding=8)
            lf.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 4, 4 if col == 0 else 0), pady=4)
            lf.columnconfigure(1, weight=0)
            lf.columnconfigure(2, weight=1)

            for r, (key, label, _, _, help_text) in enumerate(items):
                var = tk.StringVar()
                self.param_vars[key] = var
                ttk.Label(lf, text=f"{label}:").grid(row=r, column=0, sticky="w", pady=2)
                ttk.Entry(lf, textvariable=var, width=10).grid(row=r, column=1, sticky="w", padx=6, pady=2)
                ttk.Label(lf, text=help_text, foreground="#666666").grid(row=r, column=2, sticky="w", pady=2)

        # Sección inferior: progreso y consola de salida
        log_frame = ttk.LabelFrame(outer, text="Progreso y registro", padding=8)
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)

        status_row = ttk.Frame(log_frame)
        status_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        status_row.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(status_row, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(status_row, textvariable=self.status_var, width=28, anchor=tk.E).grid(row=0, column=1, sticky="e")

        self.log_text = tk.Text(log_frame, height=10, state=tk.DISABLED, wrap=tk.WORD)
        scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.grid(row=1, column=0, sticky="nsew")
        scroll.grid(row=1, column=1, sticky="ns")

    def _reset_defaults(self) -> None:
        for key, (_, _, default) in self.param_specs.items():
            self.param_vars[key].set("" if default is None else str(default))
        self._auto_adjusted_min_weight = False

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Seleccionar imagen o video",
            filetypes=[
                (
                    "Imágenes y videos",
                    "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff *.mp4 *.avi *.mov *.mkv *.webm",
                ),
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("Videos", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not path:
            return
        self.input_var.set(path)
        self._load_preview(path)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Seleccionar carpeta de salida")
        if path:
            self.out_var.set(path)
            self._refresh_ply_buttons()

    def _is_image_path(self, path: str) -> bool:
        return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS

    def _load_preview(self, path: str) -> None:
        if not os.path.isfile(path):
            self.meta_var.set("El archivo indicado no existe")
            return

        is_image = self._is_image_path(path)
        frame = None
        info = ""
        if is_image:
            frame = cv2.imread(path)
            if frame is not None:
                h, w = frame.shape[:2]
                info = f"{w}x{h} | imagen (1 frame)"
        else:
            cap = cv2.VideoCapture(path)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        h, w = frame.shape[:2]
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        info = f"{w}x{h} | {total} frames" if total > 0 else f"{w}x{h} | video"
            finally:
                cap.release()

        if frame is None:
            self._preview_photo = None
            self.preview_label.configure(image="", text="No se pudo leer la vista previa")
            self.meta_var.set("Archivo no legible por OpenCV")
            return

        self._preview_photo = _bgr_to_photoimage(frame, PREVIEW_MAX_SIZE)
        self.preview_label.configure(image=self._preview_photo, text="")
        self.meta_var.set(info)

        # Con 1 sola imagen el peso TSDF máximo por voxel es 1.0: el default 3.0 fallaría al extraer superficie
        if is_image:
            try:
                if float(self.param_vars["min_weight"].get().strip()) > 1.0:
                    self.param_vars["min_weight"].set("0.5")
                    self._auto_adjusted_min_weight = True
                    self._append_log(
                        "Nota: imagen única detectada; se ajustó min_weight a 0.5 "
                        "(el valor 3.0 requiere al menos 3 frames).\n"
                    )
            except ValueError:
                pass
        elif self._auto_adjusted_min_weight and self.param_vars["min_weight"].get().strip() == "0.5":
            self.param_vars["min_weight"].set("3.0")
            self._auto_adjusted_min_weight = False

    def _build_args(self) -> argparse.Namespace:
        input_path = self.input_var.get().strip()
        if not input_path or not os.path.isfile(input_path):
            raise ValueError("Debes seleccionar una imagen o video existente.")

        out_dir = self.out_var.get().strip() or "clouds"
        values: dict[str, object] = {"video": input_path, "out": out_dir}

        for key, (label, kind, _) in self.param_specs.items():
            raw = self.param_vars[key].get().strip()
            if kind == "optional_float":
                if raw == "":
                    values[key] = None
                    continue
                try:
                    values[key] = float(raw)
                except ValueError as exc:
                    raise ValueError(f"'{label}' debe ser numérico o quedar vacío.") from exc
            elif kind is int:
                try:
                    values[key] = int(raw)
                except ValueError as exc:
                    raise ValueError(f"'{label}' debe ser un número entero.") from exc
            else:
                try:
                    values[key] = float(raw)
                except ValueError as exc:
                    raise ValueError(f"'{label}' debe ser un número válido.") from exc

        if values["step"] < 1:  # type: ignore[operator]
            raise ValueError("El paso de frames (--step) debe ser >= 1.")
        if min(values["min_inliers"], values["loop_inliers"]) < 4:  # type: ignore[type-var]
            raise ValueError("PnP necesita al menos 4 inliers: min_inliers y loop_inliers deben ser >= 4.")

        return argparse.Namespace(**values)

    def _start_run(self) -> None:
        if self._running:
            return
        try:
            args = self._build_args()
        except ValueError as exc:
            messagebox.showerror("Parámetros inválidos", str(exc))
            return

        self._running = True
        self.run_btn.configure(state=tk.DISABLED)
        self.view_map_btn.configure(state=tk.DISABLED)
        self.view_mesh_btn.configure(state=tk.DISABLED)
        self.status_var.set("Ejecutando...")
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)
        self._append_log(f"\n=== Ejecutando sobre {args.video} ===\n")

        thread = threading.Thread(target=self._run_worker, args=(args,), daemon=True)
        thread.start()

    def _run_worker(self, args: argparse.Namespace) -> None:
        writer = _QueueWriter(self._queue)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                main.main(args)
            self._queue.put(("done", None))
        except Exception as exc:
            self._queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                self._append_log(payload)
                self._update_progress_from_line(payload)
            elif kind == "done":
                self._finish_run("Completado")
            elif kind == "error":
                self._append_log(f"ERROR: {payload}\n")
                self._finish_run("Error")
                messagebox.showerror("Error en ejecución", payload)

        self.root.after(100, self._poll_queue)

    def _update_progress_from_line(self, text: str) -> None:
        for line in text.splitlines():
            match = FRAME_PROGRESS_RE.match(line.strip())
            if not match:
                continue
            current, total = int(match.group(1)), int(match.group(2))
            if total > 0:
                if str(self.progress.cget("mode")) != "determinate":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=total)
                self.progress.configure(value=min(current, total))
                self.status_var.set(f"Frame {current}/{total}")

    def _finish_run(self, status: str) -> None:
        self._running = False
        self.progress.stop()
        if status == "Completado":
            self.progress.configure(mode="determinate", maximum=100, value=100)
        else:
            self.progress.configure(mode="determinate", value=0)
        self.status_var.set(status)
        self.run_btn.configure(state=tk.NORMAL)
        self._refresh_ply_buttons()

    def _refresh_ply_buttons(self) -> None:
        out_dir = self.out_var.get().strip() or "clouds"
        map_exists = os.path.isfile(os.path.join(out_dir, "map.ply"))
        mesh_exists = os.path.isfile(os.path.join(out_dir, "mesh.ply"))
        self.view_map_btn.configure(state=tk.NORMAL if map_exists else tk.DISABLED)
        self.view_mesh_btn.configure(state=tk.NORMAL if mesh_exists else tk.DISABLED)

    def _open_ply(self, filename: str) -> None:
        out_dir = self.out_var.get().strip() or "clouds"
        path = os.path.join(out_dir, filename)
        if not os.path.isfile(path):
            messagebox.showwarning("Archivo no encontrado", f"No existe {path}")
            return
        loader = (
            "o3d.io.read_point_cloud(sys.argv[1])"
            if filename == "map.ply"
            else "o3d.io.read_triangle_mesh(sys.argv[1])"
        )
        code = (
            "import sys, open3d as o3d; "
            f"geom = {loader}; "
            "o3d.visualization.draw_geometries([geom], window_name=sys.argv[1])"
        )
        subprocess.Popen([sys.executable, "-c", code, path])

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)


if __name__ == "__main__":
    initial = sys.argv[1] if len(sys.argv) > 1 else ""
    app_root = tk.Tk()
    Optim3DApp(app_root, initial_input=initial)
    app_root.mainloop()
