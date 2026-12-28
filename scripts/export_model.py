import os
import shutil
import subprocess
import sys
from pathlib import Path

import onnx
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TRTEXEC = Path(r"C:\TensorRT-10.16.1.11\bin\trtexec.exe")


def export_onnx(model: YOLO, batch: int, out_path: Path) -> None:
    exported = Path(
        model.export(
            format="onnx",
            imgsz=640,
            batch=batch,
            opset=17,
            dynamic=False,
            simplify=False,
        )
    )
    shutil.move(str(exported), str(out_path))
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    in_dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    print(f"[ONNX] {out_path.name}: input={in_dims}, output={out_dims}")
    assert in_dims == [batch, 3, 640, 640], f"Unexpected input shape: {in_dims}"
    assert out_dims == [batch, 84, 8400], f"Unexpected output shape: {out_dims}"


def build_engine(onnx_path: Path, engine_path: Path, fp16: bool) -> None:
    cmd = [
        str(TRTEXEC),
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--memPoolSize=workspace:1024MiB",
    ]
    if fp16:
        cmd.append("--fp16")
    print(f"[TRT] Building {engine_path.name} (fp16={fp16})...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"trtexec failed for {engine_path.name}")
    print(f"[TRT] Built {engine_path.name} ({engine_path.stat().st_size / (1024*1024):.2f} MiB)")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(MODELS_DIR)

    pt_path = MODELS_DIR / "yolov8n.pt"
    model = YOLO(str(pt_path) if pt_path.exists() else "yolov8n.pt")
    if not pt_path.exists() and Path("yolov8n.pt").exists():
        shutil.move("yolov8n.pt", str(pt_path))

    b1_onnx = MODELS_DIR / "yolov8n_b1.onnx"
    b4_onnx = MODELS_DIR / "yolov8n_b4.onnx"

    export_onnx(model, 1, b1_onnx)
    export_onnx(model, 4, b4_onnx)

    build_engine(b1_onnx, MODELS_DIR / "yolov8n_b1_fp32.engine", fp16=False)
    build_engine(b1_onnx, MODELS_DIR / "yolov8n_b1_fp16.engine", fp16=True)
    build_engine(b4_onnx, MODELS_DIR / "yolov8n_b4_fp16.engine", fp16=True)


if __name__ == "__main__":
    main()
