import json
import shutil
import sys
from pathlib import Path

import torch

LOG = Path(__file__).resolve().parents[1] / "logs" / "env.json"
GIB = 1024**3

report = {"python": sys.version.split()[0], "torch": torch.__version__,
          "torch_cuda_build": torch.version.cuda, "cuda_ok": torch.cuda.is_available()}
print(f"PyTorch {torch.__version__} (CUDA build: {torch.version.cuda})")

if not report["cuda_ok"]:
    if torch.version.cuda is None:
        print("CUDA NOT available: this is the CPU-only PyTorch. Reinstall it from "
              "https://pytorch.org/get-started/locally/")
    elif shutil.which("nvidia-smi") is None:
        print("CUDA NOT available: NVIDIA driver missing. Install it and reboot.")
    else:
        print("CUDA NOT available: update the driver, and set the laptop's GPU mode "
              "to Hybrid or Discrete.")
else:
    free, total = torch.cuda.mem_get_info()
    report["gpu"] = {"name": torch.cuda.get_device_name(0),
                     "total_gib": round(total / GIB, 2), "free_gib": round(free / GIB, 2)}
    report["gpu_plan"] = "4 GB" if total / GIB < 5 else "6 GB"  # 4 GB cards report ~3.7 GiB
    print(f"GPU     {report['gpu']['name']}")
    print(f"VRAM    {report['gpu']['total_gib']} GiB total, {report['gpu']['free_gib']} GiB free")
    print(f"Plan    {report['gpu_plan']} rules (see Architecture in the plan)")

LOG.parent.mkdir(parents=True, exist_ok=True)
LOG.write_text(json.dumps(report, indent=2))
print(f"Saved   {LOG.name}")
sys.exit(0 if report["cuda_ok"] else 1)