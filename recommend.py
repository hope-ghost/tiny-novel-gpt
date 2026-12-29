"""根据 data/ 里的语料大小，推荐该用哪档模型预设。
用法：  python recommend.py
"""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import train_config as tc, PRESET
from novel_text import corpus_size, novel_files

# (上限MB, 预设名, 参数量, 说明)
TABLE = [
    (5,    "micro",  "~7M",  "数据很少，用最小模型防过拟合"),
    (30,   "tiny",   "~16M", "小数据的稳妥选择"),
    (150,  "small",  "~33M", "数据较多才撑得起"),
    (1e9,  "medium", "~70M", "大数据；默认设置峰值约 5GB 显存"),
]


def main():
    files = novel_files(tc.data_dir)
    if not files:
        print(f"{tc.data_dir}/ 里没有 .txt 或 .epub 文件。请先放入小说文本。")
        return
    total = sum(corpus_size(path) for path in files)
    mb = total / 1e6
    print(f"检测到 {len(files)} 个文件，正文数据量 {mb:.1f} MB")
    for limit, name, params, desc in TABLE:
        if mb < limit:
            print(f"\n推荐预设：\"{name}\"（{params} 参数）—— {desc}")
            print(f"请打开 config.py，把 PRESET 改成  \"{name}\"")
            if name != PRESET:
                print(f"（当前是 \"{PRESET}\"，建议修改）")
            else:
                print(f"（当前已是 \"{PRESET}\"，无需改动）")
            break
    print("\n提示：更换模型预设需要从头训练。已有混合模型可通过新项目试用其它预设。")


if __name__ == "__main__":
    main()
