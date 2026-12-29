"""数据预处理：读 data/ 下的 TXT 和 EPUB → 训练 BPE 分词器 → 编码为二进制 token 文件。
运行一次即可：  python prepare_data.py
产物都放在 out/ 下：tokenizer.json、train.bin、val.bin、meta.pkl
"""
import os
import sys
import pickle
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# Windows 控制台默认 GBK，强制 UTF-8 输出，保证中文不乱码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import argparse
from config import (DEFAULT_VOCAB_SIZE, PRETRAINED, mark_prepared, model_config as mc,
                    read_project_meta, train_config as tc, use_project)
from novel_text import EpubError, novel_files, read_novel


def read_corpus():
    """读取 data/ 下的小说正文，合并成一个大字符串。"""
    files = novel_files(tc.data_dir)
    if not files:
        raise FileNotFoundError(
            f"在 {tc.data_dir}/ 里没找到 .txt 或 .epub 文件，请先把小说文本放进去")
    texts = []
    for path in files:
        text = read_novel(path)
        if text:
            texts.append(text)
        print(f"  读入 {path} ({len(text):,} 字符)")
    if not texts:
        raise ValueError("小说清理后没有可用正文。")
    return "\n".join(texts)


def train_tokenizer(text, *, vocab_size):
    """用 BPE 训练一个中文分词器。BPE 能自动发现常用字/词组合。"""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    # 按字节切分，中文每个字是多个字节，BPE 会把常见组合合并成一个 token
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<bos>", "<eos>"],  # 未知/开头/结尾
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    # 分块喂给训练器，避免一次性占用过多内存（照顾 16G 内存）
    def chunks():
        step = 1_000_000  # 每块 100 万字符
        for i in range(0, len(text), step):
            yield text[i:i + step]
    print("训练 BPE 分词器中...")
    tokenizer.train_from_iterator(chunks(), trainer=trainer, length=len(text))
    return tokenizer


def encode_and_save(text, tokenizer):
    """把全文编码成 token id，按 9:1 切成训练/验证集，存为 uint16 二进制。"""
    ids = tokenizer.encode(text).ids
    ids = np.array(ids, dtype=np.uint16)  # 词表<65536，用 uint16 省一半空间
    n = len(ids)
    split = int(n * 0.9)
    train_ids, val_ids = ids[:split], ids[split:]
    train_ids.tofile(os.path.join(tc.out_dir, "train.bin"))
    val_ids.tofile(os.path.join(tc.out_dir, "val.bin"))
    # 记录实际词表大小和分词器训练时使用的目标大小。
    vocab_size = tokenizer.get_vocab_size()
    with open(os.path.join(tc.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "target_vocab_size": mc.vocab_size}, f)
    print(f"总 token 数 {n:,}  训练集 {len(train_ids):,}  验证集 {len(val_ids):,}")
    return vocab_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=str, default=None,
                    help="项目名；不给则用 config.py 里的默认 data/out")
    args = ap.parse_args()
    if args.project:
        use_project(args.project)  # 切到该项目的 data_dir/out_dir，并应用其预设
    if (read_project_meta(args.project) or {}).get("mode") == PRETRAINED:
        from pretrain import prepare
        try:
            prepare(args.project)
        except (EpubError, OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        return

    os.makedirs(tc.out_dir, exist_ok=True)
    meta_path = os.path.join(tc.out_dir, "meta.pkl")
    has_checkpoint = os.path.exists(os.path.join(tc.out_dir, "ckpt.pt"))
    if has_checkpoint and os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            previous = pickle.load(f)
        if previous.get("target_vocab_size", DEFAULT_VOCAB_SIZE) != mc.vocab_size:
            raise SystemExit("当前输出目录已有模型，请用独立项目测试不同词表。")
    print("== 1/3 读取语料 ==")
    try:
        text = read_corpus()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"语料总字符数 {len(text):,}")
    tok_path = os.path.join(tc.out_dir, "tokenizer.json")
    if has_checkpoint:
        if not os.path.isfile(tok_path):
            raise SystemExit("当前模型缺少原分词器文件，请恢复 tokenizer.json 或使用独立项目。")
        print("== 2/3 复用现有模型的分词器 ==")
        tokenizer = Tokenizer.from_file(tok_path)
    else:
        print("== 2/3 训练分词器 ==")
        tokenizer = train_tokenizer(text, vocab_size=mc.vocab_size)
        tokenizer.save(tok_path)
        print(f"分词器已保存到 {tok_path}，实际词表大小 {tokenizer.get_vocab_size()}")
    print("== 3/3 编码并保存 ==")
    vocab_size = encode_and_save(text, tokenizer)
    mark_prepared(args.project, vocab_size, mc.vocab_size)
    print("完成！接下来可以开始训练")


if __name__ == "__main__":
    main()
