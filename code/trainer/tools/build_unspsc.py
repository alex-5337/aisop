"""从联合国开发计划署公开工作簿生成离线索引，只提取编码、级别和英文短名。

来源 https://www.undp.org/unspsc ，UNSPSC® 为 UNDP 注册商标。
运行 python tools/build_unspsc.py 临时目录/unspsc_english.xlsx
"""
import gzip
import hashlib
import sys
from pathlib import Path

from openpyxl import load_workbook

SOURCE = "https://www.undp.org/sites/g/files/zskgke326/files/2026-10/unspsc_english.xlsx"
SHA256 = "630a4f77718541eb56cea000a11b0c8d225de6238d96bd120d56ac0dde111034"
DEST = Path(__file__).resolve().parents[1] / "ltcore" / "db" / "unspsc.tsv.gz"
COLUMNS = ((11, 4), (8, 3), (5, 2), (2, 1))
FIRST_ROW = 14


def build(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("工作簿与 UNv260801 发布版不符，请核对 " + SOURCE)
    book = load_workbook(path, read_only=True, data_only=True)
    codes = {}
    try:
        for row in book.active.iter_rows(min_row=FIRST_ROW, values_only=True):
            column, level = next(pair for pair in COLUMNS if row[pair[0]])
            code, title = str(row[column]), row[column + 1].strip()
            if (row[0] != "UNv260801" or not code.isdigit() or len(code) != 8 or
                    not title or any(c in title for c in "\t\n\r")):
                raise ValueError("无效编码或标题 " + code)
            if codes.setdefault(code, (level, title)) != (level, title):
                raise ValueError("同一编码存在冲突 " + code)
    finally:
        book.close()
    with gzip.GzipFile(DEST, "wb", mtime=0) as out:
        for code, (level, title) in sorted(codes.items()):
            out.write(f"{code}\t{level}\t{title}\n".encode("utf-8"))
    print(f"已生成 {len(codes)} 条标准索引，文件 {DEST}")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
