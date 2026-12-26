"""虚构住户名册与门禁识别日志。"""
from datetime import datetime
import json
from pathlib import Path
import threading

import pandas as pd

from .config import ACCESS_LOG_FILE, BASELINE_REGISTRY, CURRENT_REGISTRY

_LOG_LOCK = threading.Lock()


def create_baseline_registry(enrolled_identities) -> dict:
    return {
        "description": "Olivetti 公开数据对应的模拟住户；显示名均为虚构，不代表数据人物身份。",
        "residents": {
            str(int(identity)): {
                "display_name": f"模拟住户 {index + 1:02d}",
                "source": "olivetti",
                "dataset_target": int(identity),
            }
            for index, identity in enumerate(enrolled_identities)
        },
    }


def save_registry(registry: dict, path=CURRENT_REGISTRY) -> None:
    Path(path).write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def load_registry(prefer_current: bool = True) -> dict:
    path = CURRENT_REGISTRY if prefer_current and CURRENT_REGISTRY.exists() else BASELINE_REGISTRY
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_access_log(entry: dict, path=ACCESS_LOG_FILE) -> None:
    """仅追加文本日志，不保存人脸图像。"""
    row = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        **entry,
    }
    with _LOG_LOCK:
        frame = pd.DataFrame([row])
        frame.to_csv(
            path,
            mode="a",
            header=not Path(path).exists(),
            index=False,
            encoding="utf-8-sig",
        )


def read_access_logs(path=ACCESS_LOG_FILE) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[
            "time", "source", "model", "decision", "resident", "predicted_label",
            "similarity", "threshold", "confidence", "inference_ms",
        ])
    return pd.read_csv(path, encoding="utf-8-sig")
