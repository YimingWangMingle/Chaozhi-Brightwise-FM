"""将 UCI 447 的 7 路 100 Hz 传感器转换为 Simons 主语料，按原文件行序留出末尾 221 个周期。
数据来源和署名见docs/hydraulic_source.md。依赖 numpy、pyarrow。只读取本地官方 ZIP。
"""
import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ZIP_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
SENSORS = ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1")
SOURCE = "uci-hydraulics-100hz"
SPLITS = (("train", 1984), ("validation", 221))
WIDTH = 6000
BLOCK = 64


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def batch(streams, start, count):
    x = np.empty((count, len(SENSORS), WIDTH), dtype=np.float32)
    for j, stream in enumerate(streams):
        for i in range(count):
            row = np.fromstring(stream.readline(), sep="\t", dtype=np.float32)
            if row.size != WIDTH or not np.isfinite(row).all():
                raise ValueError((SENSORS[j], start + i, row.size))
            x[i, j] = row
    v = pa.ListArray.from_arrays(
        np.arange(count * len(SENSORS) + 1, dtype=np.int32) * WIDTH,
        pa.array(x.ravel(), type=pa.float32()))
    target = pa.ListArray.from_arrays(
        np.arange(count + 1, dtype=np.int32) * len(SENSORS), v)
    return pa.table({
        "item_id": [f"{SOURCE}-cycle-{i:04d}" for i in range(start, start + count)],
        "source": [SOURCE] * count, "freq": ["10ms"] * count,
        "domain": ["industry"] * count, "subdomain": ["hydraulics"] * count,
        "target": target,
    })


def verify(path, start, count):
    seen = 0
    for chunk in pq.ParquetFile(path).iter_batches(batch_size=BLOCK):
        x = chunk.column("target")
        ids = chunk.column("item_id").to_pylist()
        expected = [f"{SOURCE}-cycle-{i:04d}" for i in range(start + seen, start + seen + len(x))]
        if (ids != expected or x.type != pa.list_(pa.list_(pa.float32()))
                or not np.all(np.diff(x.offsets.to_numpy()) == len(SENSORS))
                or not np.all(np.diff(x.values.offsets.to_numpy()) == WIDTH)
                or not np.isfinite(x.values.values.to_numpy(zero_copy_only=False)).all()):
            raise ValueError(f"校验失败 {path}")
        seen += len(x)
    if seen != count:
        raise ValueError((path, seen, count))
    print(f"{path.name}  {seen} cycles  {seen * len(SENSORS) * WIDTH:,} values  {digest(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="UCI 447 官方压缩包")
    parser.add_argument("root", type=Path, help="输出的 univariate 主语料目录")
    args = parser.parse_args()
    dest = args.root / SOURCE
    if dest.exists():
        raise FileExistsError(f"{dest} 已存在，请选择其他目录")
    if digest(args.zip_path) != ZIP_SHA256:
        raise ValueError("压缩包和已核验的 UCI 版本不一致，请检查下载完整性及上游版本")
    args.root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.root) as td:
        out = Path(td) / SOURCE
        out.mkdir()
        with ExitStack() as stack:
            z = stack.enter_context(ZipFile(args.zip_path))
            streams = [stack.enter_context(z.open(c + ".txt")) for c in SENSORS]
            start = 1
            for split, size in SPLITS:
                path = out / f"{split}-00000.parquet"
                with ExitStack() as file_stack:
                    for i in range(0, size, BLOCK):
                        rows = batch(streams, start + i, min(BLOCK, size - i))
                        if i == 0:
                            writer = file_stack.enter_context(
                                pq.ParquetWriter(path, rows.schema, compression="zstd"))
                        writer.write_table(rows)
                verify(path, start, size)
                start += size
            if any(s.read().strip() for s in streams):
                raise ValueError("原文件中有额外周期，请复核上游版本")
        out.rename(dest)


if __name__ == "__main__":
    main()
