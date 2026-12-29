"""在同一批留出章节上做等时长架构对照。"""
import argparse
import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from config import DEFAULT_VOCAB_SIZE, PRESETS, ModelConfig, TrainConfig
from model import GPT
from novel_text import EpubError, novel_files, read_novel
from prepare_data import train_tokenizer


DEPTH_TRIALS = (("tiny", False), ("tiny-deep", False), ("tiny-deep", True))
PROMPTS = ("夜色渐深，", "她推开门，发现", "他低声问道：")
CHAPTER_HEADING = re.compile(r"(?m)^[^\S\n]*第[\d〇零一二三四五六七八九十百千万]+[章节卷][^\n]{0,60}$")
GIB = 1024 ** 3


def split_corpus(data_dir):
    """留出每部小说最后约一成的章节；没有章节标题时按行切分。"""
    train, held_out = [], []
    for path in sorted(novel_files(data_dir)):
        text = read_novel(path, encoding="utf-8-sig", errors="replace")
        target = int(len(text) * 0.9)
        # 标题匹配很稀疏时，避免把大半本书误划为验证集。
        headings = [m.start() for m in CHAPTER_HEADING.finditer(text, int(len(text) * 0.8))
                    if m.start() < len(text) * 0.97]
        if headings:
            cut = min(headings, key=lambda pos: abs(pos - target))
        else:
            line_end = text.find("\n", target)
            cut = line_end + 1 if 0 <= line_end < len(text) - 1 else target
        if cut > 0 and text[cut:].strip():
            train.append(text[:cut])
            held_out.append(text[cut:])
    if not train:
        raise SystemExit(f"{data_dir} 中没有足够的 TXT 或 EPUB 语料。")
    return "\n".join(train), held_out


def sample_passages(held_out, max_passages):
    """在留出的文本里等距抽取不重叠的片段，两种词表都用这批原文。"""
    chars = 512
    candidates = [text[start:start + chars] for text in held_out
                  for start in range(0, len(text), chars)]
    count = min(max_passages, len(candidates))
    return [candidates[i * len(candidates) // count] for i in range(count)]


def encode_training(text, tokenizer):
    # 大语料分块编码，避免让一个 Encoding 同时保留所有 token 的偏移信息。
    chunks = []
    for start in range(0, len(text), 500_000):
        ids = tokenizer.encode(text[start:start + 500_000]).ids
        chunks.append(torch.tensor(ids, dtype=torch.int32))
    return torch.cat(chunks)


def encode_validation(passages, tokenizers, block_size):
    """长片段按原文拆分，直到两种词表都能用完整片段评分。"""
    batches = {name: [] for name in tokenizers}
    scored_bytes = 0
    pending = list(reversed(passages))
    while pending:
        text = pending.pop()
        ids = {name: tok.encode(text).ids for name, tok in tokenizers.items()}
        if any(len(tokens) > block_size for tokens in ids.values()):
            midpoint = len(text) // 2
            pending.extend((text[midpoint:], text[:midpoint]))
            continue
        for name, tokens in ids.items():
            bos = tokenizers[name].token_to_id("<bos>")
            batches[name].append(torch.tensor([bos] + tokens, dtype=torch.long))
        scored_bytes += len(text.encode("utf-8"))
    return batches, scored_bytes


@torch.inference_mode()
def validation_bpb(model, sequences, scored_bytes, batch_size):
    model.eval()
    nats = 0.0
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        x = pad_sequence([seq[:-1] for seq in batch], batch_first=True).cuda()
        y = pad_sequence([seq[1:] for seq in batch], batch_first=True, padding_value=-1).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
            nats += (loss * (y != -1).sum()).item()
    return nats / (math.log(2) * scored_bytes)


def run_trial(name, cfg, tc, data, sequences, scored_bytes, tokenizer, seconds):
    torch.manual_seed(tc.seed)
    model = GPT(cfg).cuda()
    optimizer = model.configure_optimizers(tc.weight_decay, tc.learning_rate,
                                           (tc.beta1, tc.beta2), "cuda")
    initial_bpb = validation_bpb(model, sequences, scored_bytes, tc.batch_size)
    model.train()
    rng = torch.Generator().manual_seed(tc.seed)
    positions = torch.arange(cfg.block_size + 1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    steps, elapsed, next_log = 0, 0.0, 30.0
    while elapsed < seconds:
        progress = elapsed / seconds
        lr = tc.learning_rate * min(1.0, (progress + 0.005) / 0.1)
        if progress >= 0.1:
            cosine = (1.0 + math.cos(math.pi * (progress - 0.1) / 0.9)) / 2.0
            lr = tc.min_lr + (tc.learning_rate - tc.min_lr) * cosine
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(tc.grad_accum_steps):
            offsets = torch.randint(len(data) - cfg.block_size, (tc.batch_size,), generator=rng)
            batch = data[offsets[:, None] + positions].to(device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(batch[:, :-1].contiguous(), batch[:, 1:].contiguous())
            (loss / tc.grad_accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        optimizer.step()
        torch.cuda.synchronize()
        steps += 1
        elapsed = time.perf_counter() - start
        if elapsed >= next_log:
            print(f"{name}: {elapsed:.0f}s / {seconds:g}s, {steps} 步", flush=True)
            next_log += 30

    peak_gib = torch.cuda.max_memory_allocated() / GIB
    trained_tokens = steps * tc.grad_accum_steps * tc.batch_size * cfg.block_size
    del optimizer
    final_bpb = validation_bpb(model, sequences, scored_bytes, tc.batch_size)
    samples = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for prompt in PROMPTS:
            torch.manual_seed(tc.seed)
            ids = tokenizer.encode(prompt).ids
            x = torch.tensor([ids], device="cuda")
            y = model.generate(x, max_new_tokens=64)
            samples[prompt] = tokenizer.decode(y[0].tolist())
    return dict(preset=name, params=model.num_params(), vocab_size=cfg.vocab_size,
                n_layer=cfg.n_layer, conv_layers=cfg.conv_layers, qk_norm=cfg.qk_norm,
                seconds=elapsed, steps=steps,
                trained_tokens=trained_tokens, tokens_per_second=trained_tokens / elapsed,
                peak_gib=peak_gib, initial_bpb=initial_bpb, val_bpb=final_bpb, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="包含 TXT 或 EPUB 小说的目录")
    parser.add_argument("--seconds", type=float, default=180, help="每组训练秒数")
    parser.add_argument("--vram-gib", type=float, default=4, help="PyTorch CUDA 分配器上限（GiB）")
    parser.add_argument("--output", type=Path, help="JSON 报告路径")
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and math.isfinite(args.vram_gib)
            and args.seconds > 0 and args.vram_gib > 0):
        parser.error("训练时长和显存上限必须为有限的正数")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("对照实验需要支持 BF16 的 CUDA 显卡")
    torch.set_num_threads(2)
    total_vram = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(args.vram_gib * GIB / total_vram, 1.0))

    try:
        text, held_out = split_corpus(args.data_dir)
    except EpubError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"训练文本 {len(text):,} 字符，留出 {sum(map(len, held_out)):,} 字符", flush=True)
    tc = TrainConfig()
    defaults = ModelConfig(vocab_size=DEFAULT_VOCAB_SIZE)
    configs = {name: replace(defaults, **PRESETS[name]) for name in dict(DEPTH_TRIALS)}
    tokenizers, training = {}, {}
    tokenizers_by_size = {}
    for name, cfg in configs.items():
        if cfg.vocab_size not in tokenizers_by_size:
            print(f"准备 {name} 分词器 ({cfg.vocab_size:,})", flush=True)
            tok = train_tokenizer(text, vocab_size=cfg.vocab_size)
            tokenizers_by_size[cfg.vocab_size] = (tok, encode_training(text, tok))
        tok, tokens = tokenizers_by_size[cfg.vocab_size]
        tokenizers[name] = tok
        cfg.vocab_size = tok.get_vocab_size()
        training[name] = tokens
        if len(training[name]) <= cfg.block_size:
            parser.error(f"{name} 的训练语料不足 {cfg.block_size + 1} 个 token")
        print(f"{name}: {len(training[name]):,} 个训练 token", flush=True)

    seqs, scored_bytes = encode_validation(sample_passages(held_out, 384), tokenizers,
                                           configs["tiny"].block_size)
    report = dict(gpu=torch.cuda.get_device_name(0), seed=tc.seed, batch_size=tc.batch_size,
                  grad_accum_steps=tc.grad_accum_steps, target_seconds=args.seconds,
                  allocator_cap_gib=args.vram_gib, scored_bytes=scored_bytes, results=[])
    for base, use_norm in DEPTH_TRIALS:
        name = base + (" + QK-Norm" if use_norm else "")
        print(f"开始 {name}", flush=True)
        trial = run_trial(name, replace(configs[base], qk_norm=use_norm), tc, training[base],
                          seqs[base], scored_bytes, tokenizers[base], args.seconds)
        report["results"].append(trial)
        print(json.dumps(trial, ensure_ascii=False), flush=True)
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
