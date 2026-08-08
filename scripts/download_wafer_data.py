"""下载晶圆探针测试数据到本地 datasets/wafer_probe/ 目录。

数据来源（GitHub 公开仓库，无需登录）：
- XGBoost_probe_postbi_combine.csv  # 每 Die 一行，含 X/Y 坐标 + 电性参数
- test_limits.csv                   # 每个测试参数的规格上下限（用于派生 pass/fail）

用法：
    uv run python scripts/download_wafer_data.py
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

REPO_RAW = "https://raw.githubusercontent.com/SparrowChang/Machine-learning-project/master/Datasets"
FILES = {
    "XGBoost_probe_postbi_combine.csv": "probe_combine.csv",
    "test_limits.csv": "test_limits.csv",
}

# 预期 SHA256（首次下载后回填，便于后续一致性校验）
EXPECTED_SHA256 = {
    "probe_combine.csv": "0f7c4394c357a555d4d899f988b260b9af1de2794653a322246d364c4c4fa861",
    "test_limits.csv": "ac127b02689413a14a8de0f34a44bb128d8aa56d95690272c5343f2980275bca",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 5, timeout: int = 120) -> None:
    for attempt in range(1, retries + 1):
        try:
            print(f"[{attempt}/{retries}] 下载 {url}")
            urllib.request.urlretrieve(url, dest)
            size = dest.stat().st_size
            print(f"  完成，大小: {size / 1024:.1f} KB（{size} bytes）")
            return
        except Exception as exc:  # noqa: BLE001 - 网络不稳定时重试
            print(f"  失败: {exc}")
            if attempt == retries:
                raise
    raise RuntimeError(f"下载失败: {url}")


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "datasets" / "wafer_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    for remote_name, local_name in FILES.items():
        dest = out_dir / local_name
        if dest.exists():
            print(f"已存在，跳过: {dest}")
        else:
            download(f"{REPO_RAW}/{remote_name}", dest)

    print("\n校验 SHA256:")
    for local_name in FILES.values():
        p = out_dir / local_name
        digest = sha256_of(p)
        expected = EXPECTED_SHA256.get(local_name)
        status = "OK" if (expected is None or digest == expected) else "MISMATCH"
        print(f"  {local_name}: {digest} {status}")


if __name__ == "__main__":
    main()