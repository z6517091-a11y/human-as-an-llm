#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Human-as-an-LLM v2:
支持真实大模型词表 (Qwen2.5 / DeepSeek / GPT-4o tiktoken / jieba / basic)，
亲自扮演自回归语言模型，预测下一个 Token 并计算 Cross-Entropy Loss 与 Perplexity。
"""

import argparse
import importlib.util
import logging
import math
import os
import random
import re
import sys
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC_NS = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"

USE_COLOR = sys.stdout.isatty()
if os.name == "nt" and USE_COLOR:
    os.system("")


def c(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def display_width(s: str) -> int:
    w = 0
    for ch in s:
        eaw = unicodedata.east_asian_width(ch)
        w += 2 if eaw in ("W", "F") else 1
    return w


def pad_right(s: str, target_width: int) -> str:
    diff = max(0, target_width - display_width(s))
    return s + " " * diff


# ==================== 1. 文档读取 ====================

def extract_text_from_docx(filepath: str) -> str:
    with zipfile.ZipFile(filepath, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("不是有效的 .docx 文件（未找到 word/document.xml）")
        xml_content = zf.read("word/document.xml")

    root = ET.fromstring(xml_content)
    body = root.find(f"{W_NS}body")
    if body is None:
        return ""

    parts = []

    def walk(elem):
        tag = elem.tag
        if tag == f"{MC_NS}Fallback" or tag == f"{W_NS}del":
            return
        if tag == f"{W_NS}t":
            if elem.text:
                parts.append(elem.text)
            return
        if tag == f"{W_NS}tab":
            parts.append("\t")
            return
        if tag in (f"{W_NS}br", f"{W_NS}cr"):
            parts.append("\n")
            return

        for child in elem:
            walk(child)

        if tag == f"{W_NS}p":
            parts.append("\n")

    walk(body)
    return "".join(parts)


def load_document(filepath: str) -> str:
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"找不到文件: {filepath}")

    lower = filepath.lower()
    if lower.endswith(".docx"):
        return extract_text_from_docx(filepath)
    elif lower.endswith((".txt", ".md")):
        for enc in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                with open(filepath, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise ValueError("无法识别纯文本文件编码")
    elif lower.endswith(".doc"):
        raise ValueError("暂不支持旧版二进制 .doc 格式，请先另存为 .docx。")
    else:
        return extract_text_from_docx(filepath)


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t\u00a0\u3000]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


# ==================== 2. 多引擎 Tokenizer ====================

BASIC_TOKEN_PATTERN = re.compile(
    r"\n"
    r"| ?\d+(?:\.\d+)+"
    r"| ?[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
    r"| ?[\u4e00-\u9fff\u3400-\u4dbf]"
    r"| ?[^\sA-Za-z0-9\u4e00-\u9fff\u3400-\u4dbf]"
)


def tokenize_basic(norm_text: str):
    tokens = BASIC_TOKEN_PATTERN.findall(norm_text)
    return tokens, None, "basic (内置基础正则)"


def tokenize_jieba(norm_text: str):
    try:
        import jieba
    except ImportError:
        raise ImportError("未安装 jieba，请运行: pip install jieba")

    jieba.setLogLevel(logging.WARNING)
    raw_parts = list(jieba.cut(norm_text, HMM=True))
    tokens = []
    pending_space = ""
    for p in raw_parts:
        if not p:
            continue
        if p == " ":
            pending_space += " "
        elif p == "\n":
            pending_space = ""
            tokens.append("\n")
        else:
            tokens.append(pending_space + p)
            pending_space = ""
    return tokens, None, "jieba (中文词级分词)"


def tokenize_tiktoken(norm_text: str, encoding_name: str = "o200k_base"):
    try:
        import tiktoken
    except ImportError:
        raise ImportError("未安装 tiktoken，请运行: pip install tiktoken")

    enc = tiktoken.get_encoding(encoding_name)
    raw_ids = enc.encode(norm_text, disallowed_special=())

    tokens = []
    token_ids = []
    buf = b""
    buf_ids = []

    for tid in raw_ids:
        buf += enc.decode_single_token_bytes(tid)
        buf_ids.append(tid)
        try:
            piece = buf.decode("utf-8")
            tokens.append(piece)
            id_str = str(buf_ids[0]) if len(buf_ids) == 1 else "+".join(map(str, buf_ids))
            token_ids.append(id_str)
            buf = b""
            buf_ids = []
        except UnicodeDecodeError:
            continue

    if buf:
        tokens.append(buf.decode("utf-8", errors="replace"))
        token_ids.append("+".join(map(str, buf_ids)))

    label_map = {
        "o200k_base": "tiktoken o200k_base (GPT-4o BPE)",
        "cl100k_base": "tiktoken cl100k_base (GPT-4 BPE)",
    }
    return tokens, token_ids, label_map.get(encoding_name, f"tiktoken ({encoding_name})")


def tokenize_hf(norm_text: str, model_name: str = "Qwen/Qwen2.5-7B"):
    try:
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging
    except ImportError:
        raise ImportError("未安装 transformers，请运行: pip install transformers")

    hf_logging.set_verbosity_error()
    try:
        hf_tok = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        raise RuntimeError(
            f"加载 HuggingFace 分词器 '{model_name}' 失败: {e}\n"
            f"提示：如果网络访问 HuggingFace 受限，可加参数 --hf-mirror 重试。"
        )

    raw_ids = hf_tok.encode(norm_text, add_special_tokens=False)
    tokens = []
    token_ids = []
    buf_ids = []

    for tid in raw_ids:
        buf_ids.append(tid)
        piece = hf_tok.decode(buf_ids, clean_up_tokenization_spaces=False)
        if "\ufffd" not in piece or len(buf_ids) >= 4:
            tokens.append(piece)
            id_str = str(buf_ids[0]) if len(buf_ids) == 1 else "+".join(map(str, buf_ids))
            token_ids.append(id_str)
            buf_ids = []

    if buf_ids:
        piece = hf_tok.decode(buf_ids, clean_up_tokenization_spaces=False)
        tokens.append(piece)
        token_ids.append("+".join(map(str, buf_ids)))

    return tokens, token_ids, f"HuggingFace ({model_name})"


def run_tokenizer(raw_text: str, mode: str):
    norm_text = normalize_text(raw_text)
    if mode == "basic":
        return tokenize_basic(norm_text)
    if mode == "jieba":
        return tokenize_jieba(norm_text)
    if mode in ("o200k", "o200k_base", "gpt4o"):
        return tokenize_tiktoken(norm_text, "o200k_base")
    if mode in ("cl100k", "cl100k_base", "gpt4"):
        return tokenize_tiktoken(norm_text, "cl100k_base")
    if mode == "qwen":
        return tokenize_hf(norm_text, "Qwen/Qwen2.5-7B")
    if mode == "deepseek":
        return tokenize_hf(norm_text, "deepseek-ai/DeepSeek-V3")
    if mode.startswith("hf:"):
        return tokenize_hf(norm_text, mode[3:])
    raise ValueError(f"未知的 tokenizer 模式: {mode}")


def select_tokenizer_interactively() -> str:
    has_tiktoken = importlib.util.find_spec("tiktoken") is not None
    has_jieba = importlib.util.find_spec("jieba") is not None
    has_hf = importlib.util.find_spec("transformers") is not None

    def tag(ok: bool) -> str:
        return c("已安装", "32") if ok else c("未安装", "90")

    print("\n请选择 Tokenizer (分词器):")
    print(f"  [1] {c('o200k', '1;36')}    OpenAI GPT-4o 真实 BPE 词表    ({tag(has_tiktoken)})")
    print(f"  [2] {c('jieba', '1;36')}    中文词级分词（纯语义预测）       ({tag(has_jieba)})")
    print(f"  [3] {c('qwen', '1;36')}     Qwen2.5 真实国产大模型词表       ({tag(has_hf)})")
    print(f"  [4] {c('basic', '1;36')}    内置基础正则分词（单字级）       ({c('可用', '32')})")
    print(c("  (也可直接输入 hf:模型名，例如 hf:deepseek-ai/DeepSeek-V3)", "90"))

    # 智能推荐默认项
    if has_hf:
        default_choice = "3"
    elif has_tiktoken:
        default_choice = "1"
    elif has_jieba:
        default_choice = "2"
    else:
        default_choice = "4"

    raw = input(f"选择 [1-4] (默认 {default_choice}): ").strip() or default_choice
    mapping = {"1": "o200k", "2": "jieba", "3": "qwen", "4": "basic"}
    return mapping.get(raw, raw)


# ==================== 3. 类别识别与干扰项生成 ====================

CHINESE_TOKEN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def is_chinese_token(tok: str) -> bool:
    """只接受完全由汉字组成的 Token，不包含空格、标点、英文或数字。"""
    return CHINESE_TOKEN_PATTERN.fullmatch(tok) is not None


def token_category(tok: str):
    """细分 Token 类型（含中文字词长度、英文、数字、标点、换行与空格属性）"""
    has_lead_space = tok.startswith(" ")
    has_nl = "\n" in tok
    core = tok.strip()

    if not core:
        return (has_lead_space, has_nl, "ws")

    has_cjk = bool(re.search(r"[\u4e00-\u9fff\u3400-\u4dbf]", core))
    has_alnum = bool(re.search(r"[A-Za-z0-9]", core))

    if has_cjk and not has_alnum:
        if re.fullmatch(r"[\u4e00-\u9fff\u3400-\u4dbf]+", core):
            bucket = "cjk_1" if len(core) == 1 else "cjk_multi"
            return (has_lead_space, has_nl, bucket)
        return (has_lead_space, has_nl, "cjk_mix")
    if has_alnum and not has_cjk:
        if re.fullmatch(r"[0-9.,%-]+", core):
            return (has_lead_space, has_nl, "num")
        return (has_lead_space, has_nl, "en")
    if has_cjk and has_alnum:
        return (has_lead_space, has_nl, "mix")
    return (has_lead_space, has_nl, "punct")


def format_token_display(tok: str) -> str:
    if tok == "\n":
        return r"[换行\n]"
    if tok.strip(" \t\n\r") == "":
        vis = tok.replace("\n", r"\n").replace("\t", r"\t").replace(" ", "␣")
        return f"[空白:{vis}]"
    vis = tok.replace("\n", r"\n").replace("\t", r"\t")
    if vis.startswith(" "):
        vis = "␣" + vis[1:]
    if vis.endswith(" "):
        vis = vis[:-1] + "␣"
    return f"「{vis}」"


class CorpusStats:
    def __init__(self, tokens, real_token_ids=None):
        self.tokens = tokens
        self.vocab_counts = Counter(tokens)
        self.chinese_vocab_counts = Counter({
            tok: count
            for tok, count in self.vocab_counts.items()
            if is_chinese_token(tok)
        })

        if real_token_ids is not None:
            self.tok2id = {}
            for tok, tid in zip(tokens, real_token_ids):
                if tok not in self.tok2id:
                    self.tok2id[tok] = tid
        else:
            self.tok2id = {
                tok: str(idx)
                for idx, (tok, _) in enumerate(self.vocab_counts.most_common())
            }

        self.bigram = defaultdict(Counter)
        self.trigram = defaultdict(Counter)
        self.by_cat = defaultdict(Counter)
        self.by_cjk_group = defaultdict(Counter)
        self.by_base_type = defaultdict(Counter)

        for i, tok in enumerate(tokens):
            cat = token_category(tok)
            self.by_cat[cat][tok] += 1
            self.by_base_type[cat[2]][tok] += 1
            if cat[2].startswith("cjk"):
                self.by_cjk_group[(cat[0], cat[1])][tok] += 1
            if i >= 1:
                self.bigram[tokens[i - 1]][tok] += 1
            if i >= 2:
                self.trigram[(tokens[i - 2], tokens[i - 1])][tok] += 1

    @staticmethod
    def _sample_weighted_unique(counter: Counter, exclude: set, k: int, power: float = 1.0):
        if k <= 0 or not counter:
            return []
        pool = [
            (tok, cnt ** power)
            for tok, cnt in counter.items()
            if tok not in exclude and is_chinese_token(tok)
        ]
        selected = []
        while pool and len(selected) < k:
            toks, weights = zip(*pool)
            pick = random.choices(toks, weights=weights, k=1)[0]
            selected.append(pick)
            exclude.add(pick)
            pool = [(t, w) for t, w in pool if t != pick]
        return selected

    def build_candidates(self, pos: int, k: int) -> list:
        true_tok = self.tokens[pos]
        if not is_chinese_token(true_tok):
            raise ValueError(f"目标 Token 不是纯汉字，不能生成候选项: {true_tok!r}")

        actual_k = min(k, len(self.chinese_vocab_counts))
        need = actual_k - 1

        exclude = {true_tok}
        distractors = []

        # 1. Trigram 上下文真实出现过的词
        if pos >= 2 and len(distractors) < need:
            ctx2 = (self.tokens[pos - 2], self.tokens[pos - 1])
            distractors.extend(
                self._sample_weighted_unique(
                    self.trigram.get(ctx2), exclude, need - len(distractors), power=1.0
                )
            )

        # 2. Bigram 上下文真实出现过的词
        if pos >= 1 and len(distractors) < need:
            ctx1 = self.tokens[pos - 1]
            distractors.extend(
                self._sample_weighted_unique(
                    self.bigram.get(ctx1), exclude, need - len(distractors), power=0.8
                )
            )

        # 3. 精确同类别（如同为中文多字词、同前导空格属性）
        cat = token_category(true_tok)
        if len(distractors) < need:
            distractors.extend(
                self._sample_weighted_unique(
                    self.by_cat.get(cat), exclude, need - len(distractors), power=0.45
                )
            )

        # 4. 宽泛中文类别兜底（单字/多字可互相补充）
        if len(distractors) < need and cat[2].startswith("cjk"):
            distractors.extend(
                self._sample_weighted_unique(
                    self.by_cjk_group.get((cat[0], cat[1])), exclude, need - len(distractors), power=0.45
                )
            )

        # 5. 同基础类型（忽略换行/空格差异）
        if len(distractors) < need:
            distractors.extend(
                self._sample_weighted_unique(
                    self.by_base_type.get(cat[2]), exclude, need - len(distractors), power=0.45
                )
            )

        # 6. 全局词表兜底
        if len(distractors) < need:
            distractors.extend(
                self._sample_weighted_unique(
                    self.chinese_vocab_counts, exclude, need - len(distractors), power=0.35
                )
            )

        options = [true_tok] + distractors
        random.shuffle(options)
        return options


# ==================== 4. 交互与 Loss 计算 ====================

def build_conf_probs(chosen_idx: int, k: int, conf: float) -> list:
    if k == 1:
        return [1.0]
    rest = (1.0 - conf) / (k - 1)
    probs = [rest] * k
    probs[chosen_idx] = conf
    return probs


def parse_prediction(raw: str, k: int, default_conf: float = 0.70):
    text = raw.strip()
    if not text:
        return ("INVALID", None, None)

    low = text.lower()
    if low in ("q", "quit", "exit"):
        return ("QUIT", None, None)
    if low in ("s", "skip"):
        return ("SKIP", None, None)

    parts = re.split(r"[\s,，]+", text)

    if len(parts) == 1:
        try:
            idx = int(parts[0])
        except ValueError:
            return ("INVALID", None, None)
        if not (1 <= idx <= k):
            return ("INVALID", None, None)
        return ("OK", build_conf_probs(idx - 1, k, default_conf), idx - 1)

    if len(parts) == 2 and k >= 3:
        try:
            idx = int(parts[0])
            raw_conf = parts[1].rstrip("%")
            val = float(raw_conf)
        except ValueError:
            return ("INVALID", None, None)

        if not (1 <= idx <= k):
            return ("INVALID", None, None)

        if "%" not in parts[1] and "." in parts[1] and 0.0 <= val <= 1.0:
            conf = val
        elif 0.0 <= val <= 100.0:
            conf = val / 100.0
        else:
            return ("INVALID", None, None)

        return ("OK", build_conf_probs(idx - 1, k, conf), idx - 1)

    if len(parts) == k:
        weights = []
        for p in parts:
            try:
                v = float(p.rstrip("%"))
            except ValueError:
                return ("INVALID", None, None)
            if v < 0:
                return ("INVALID", None, None)
            weights.append(v)

        total = sum(weights)
        if total <= 0:
            return ("INVALID", None, None)

        probs = [w / total for w in weights]
        top_idx = max(range(k), key=lambda i: probs[i])
        return ("OK", probs, top_idx)

    return ("INVALID", None, None)


def run_epoch(stats: CorpusStats, step_plan: list, window_size: int, epoch_num: int):
    tokens = stats.tokens
    records = []
    total_steps = len(step_plan)

    print("\n" + c("=" * 68, "36"))
    print(c(f"  Epoch {epoch_num} 开始 | 待预测步数: {total_steps} | Context Window: {window_size} tokens", "1;36"))
    print(c("  操作: '1' (默认70%) | '1 95' (自定义95%置信度) | '60 20 10 5 5' (全分布)", "90"))
    print(c("        's' 跳过当前 | 'q' 提前结算", "90"))
    print(c("=" * 68, "36"))

    for step_i, (pos, options) in enumerate(step_plan, start=1):
        ctx_start = max(0, pos - window_size)
        ctx_tokens = tokens[ctx_start:pos]
        ctx_text = "".join(ctx_tokens)
        prefix = c("……[前文已超出上下文窗口] ", "90") if ctx_start > 0 else ""

        avg_loss_str = (
            f"{sum(r['loss'] for r in records) / len(records):.4f}"
            if records
            else "-"
        )
        print(
            f"\n{c(f'[Step {step_i}/{total_steps}]', '1;34')} "
            f"Token索引: {pos} | 上下文长度: {len(ctx_tokens)}/{window_size} | "
            f"当前平均 Loss: {c(avg_loss_str, '1;33')}"
        )
        print(c("-" * 68, "90"))
        print(f"{prefix}{ctx_text}{c('【 ? 】', '1;33;44')}")
        print(c("-" * 68, "90"))

        k = len(options)
        labels = [format_token_display(tok) for tok in options]
        col_w = max(20, max(display_width(lb) for lb in labels) + 2)

        for idx, (tok, label) in enumerate(zip(options, labels), start=1):
            tid = stats.tok2id[tok]
            print(f"  [{c(str(idx), '1;32')}] {pad_right(label, col_w)} {c(f'(Token ID: {tid})', '90')}")

        while True:
            try:
                raw = input(c("\n你的预测分布 > ", "1;37"))
            except (EOFError, KeyboardInterrupt):
                print("\n收到中断信号，进入结算...")
                return records

            action, probs, top_idx = parse_prediction(raw, k)
            if action == "QUIT":
                return records
            if action == "SKIP":
                print(c(f"⏭  已跳过。真实 Token 是: {format_token_display(tokens[pos])}", "90"))
                break
            if action == "OK":
                true_tok = tokens[pos]
                true_idx = options.index(true_tok)
                p_true = probs[true_idx]
                exploded = False
                if p_true < 1e-4:
                    loss = -math.log(1e-4)
                    exploded = True
                else:
                    loss = -math.log(p_true)

                is_hit = (top_idx == true_idx)
                snippet = "".join(tokens[max(0, pos - 10):pos])

                records.append(
                    {
                        "pos": pos,
                        "snippet": snippet,
                        "true_tok": true_tok,
                        "pred_tok": options[top_idx],
                        "p_true": p_true,
                        "loss": loss,
                        "is_hit": is_hit,
                    }
                )

                if is_hit:
                    mark = c("✓ 命中!", "1;32")
                else:
                    mark = c(f"✗ 偏离 (你首选了 {format_token_display(options[top_idx])})", "1;31")

                warn = c(" [💥梯度爆炸! 0%置信度猜错，Loss截断为9.21]", "1;31") if exploded else ""
                print(
                    f"  {mark} | 真实: {c(format_token_display(true_tok), '1;36')} | "
                    f"分配概率 P={p_true * 100:.1f}% | 本步 Loss={c(f'{loss:.4f}', '1;33')}{warn}"
                )
                break

            print(c(f"  输入格式有误，请输入 1~{k}、'编号 置信度' 或 {k} 个权重数字。", "31"))

    return records


def print_report(records: list, k: int, epoch_num: int):
    print("\n" + c("=" * 68, "35"))
    print(c(f"  Human-LLM 评估报告 (Epoch {epoch_num})", "1;35"))
    print(c("=" * 68, "35"))

    if not records:
        print("  本次未完成任何有效预测。")
        return None

    n = len(records)
    hits = sum(1 for r in records if r["is_hit"])
    acc = hits / n
    mean_loss = sum(r["loss"] for r in records) / n
    ppl = math.exp(mean_loss)

    rand_loss = math.log(k)
    rand_ppl = float(k)

    print(f"  有效预测步数 (Tokens)   : {n}")
    print(f"  Top-1 准确率 (Accuracy) : {hits}/{n} ({acc * 100:.1f}%)")
    print(f"  平均 Cross-Entropy Loss : {c(f'{mean_loss:.4f}', '1;33')} nats")
    print(f"  困惑度 (Perplexity, PPL): {c(f'{ppl:.2f}', '1;36')}")
    print(c("-" * 68, "90"))
    print(f"  [随机盲猜基准 (K={k})]   Loss = {rand_loss:.4f} | PPL = {rand_ppl:.2f}")

    if mean_loss < rand_loss * 0.4:
        verdict = "神级拟合！你的上下文注意力机制已经完全理解了这篇文档。"
    elif mean_loss < rand_loss * 0.75:
        verdict = "训练良好的 Human-GPT！预测显著优于随机基线。"
    elif mean_loss < rand_loss:
        verdict = "略胜随机猜测。真实词表切分后是不是明显变难了？"
    else:
        verdict = "Loss 高于随机基线（通常是过度自信且猜错导致），建议调小置信度再试！"
    print(f"  综合评价: {c(verdict, '1;32' if mean_loss < rand_loss else '1;31')}")

    worst = sorted(records, key=lambda r: r["loss"], reverse=True)[:3]
    if worst and worst[0]["loss"] > 0.5:
        print(c("\n  最让你意外的瞬间 (Loss 最高的 Token):", "1;37"))
        for r in worst:
            if r["loss"] <= 0.5:
                continue
            ctx = r["snippet"].replace("\n", r"\n")
            if len(ctx) > 26:
                ctx = "..." + ctx[-26:]
            print(
                f"    · ...{ctx} -> 真实 {format_token_display(r['true_tok'])} "
                f"(你选 {format_token_display(r['pred_tok'])}, P={r['p_true']*100:.1f}%, Loss={r['loss']:.2f})"
            )

    print(c("=" * 68, "35"))
    return mean_loss


# ==================== 5. 主程序入口 ====================

def prompt_int(msg: str, default: int, min_val: int = 1) -> int:
    raw = input(f"{msg} (默认 {default}): ").strip()
    if not raw:
        return default
    try:
        return max(min_val, int(raw))
    except ValueError:
        print(c(f"输入无效，已使用默认值 {default}", "33"))
        return default


def main():
    parser = argparse.ArgumentParser(description="亲自体验 LLM：支持真实分词器的逐 Token 预测与 Loss 评估")
    parser.add_argument("file", nargs="?", help="docx（或 txt/md）文件路径")
    parser.add_argument(
        "-t", "--tokenizer", default=None,
        help="分词器: qwen | o200k | cl100k | jieba | deepseek | basic | hf:<模型名>"
    )
    parser.add_argument("-w", "--window", type=int, default=None, help="上下文窗口大小（默认 64）")
    parser.add_argument("-n", "--steps", type=int, default=None, help="预测步数（默认 20）")
    parser.add_argument("-k", "--choices", type=int, default=5, help="每步候选 Token 数（默认 5）")
    parser.add_argument("--random", action="store_true", help="从文档随机位置开始预测")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--hf-mirror", action="store_true", help="使用 hf-mirror.com 镜像加载 HuggingFace 词表")
    args = parser.parse_args()

    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    if args.seed is not None:
        random.seed(args.seed)

    print(c("\n🧠 Welcome to Human-as-an-LLM v2!", "1;36"))

    filepath = args.file
    if not filepath:
        filepath = input("请输入 .docx 文件路径 (可直接拖入终端): ").strip().strip('"').strip("'")
    else:
        filepath = filepath.strip().strip('"').strip("'")

    try:
        raw_text = load_document(filepath)
    except Exception as e:
        print(c(f"读取文件失败: {e}", "31"))
        sys.exit(1)

    tok_mode = args.tokenizer
    if not tok_mode:
        tok_mode = select_tokenizer_interactively()

    print(c(f"\n⏳ 正在使用 [{tok_mode}] 对文档分词...", "90"))
    try:
        tokens, real_ids, tok_desc = run_tokenizer(raw_text, tok_mode)
    except Exception as e:
        print(c(f"\n分词失败: {e}", "31"))
        sys.exit(1)

    if len(tokens) < 10:
        print(c(f"文档有效 Token 过少（仅 {len(tokens)} 个），无法进行预测体验。", "31"))
        sys.exit(1)

    stats = CorpusStats(tokens, real_token_ids=real_ids)
    if len(stats.chinese_vocab_counts) < 2:
        print(c("文档中不同的纯汉字 Token 少于 2 个，无法生成汉字候选项。", "31"))
        sys.exit(1)

    preview = " | ".join(format_token_display(t) for t in tokens[:10])
    print(
        f"\n📄 文档加载完成: {c(os.path.basename(filepath), '1;37')}\n"
        f"   Tokenizer   : {c(tok_desc, '1;36')}\n"
        f"   总 Token 数 : {len(tokens)}   |   文档内去重词数: {len(stats.vocab_counts)}\n"
        f"   纯汉字候选数: {len(stats.chinese_vocab_counts)}\n"
        f"   分词预览    : {preview} ..."
    )

    if args.file is None:
        window_size = args.window if args.window is not None else prompt_int("设置上下文窗口大小 (Context Window)", 64, min_val=4)
        steps = args.steps if args.steps is not None else prompt_int("设置本轮预测步数", 20, min_val=1)
        if not args.random:
            pos_choice = input("起始位置: [1] 从开头预热后开始 (默认)  [2] 随机位置开始 > ").strip()
            use_random_start = (pos_choice == "2")
        else:
            use_random_start = True
    else:
        window_size = args.window if args.window is not None else 64
        steps = args.steps if args.steps is not None else 20
        use_random_start = args.random

    warmup = min(15, max(1, len(tokens) // 4))

    # 只在“下一个 Token 是纯汉字”的位置进行预测。
    # 英文、数字、标点仍保留在原文和上下文中，但它们不会成为预测目标。
    eligible_positions = [
        pos for pos in range(warmup, len(tokens))
        if is_chinese_token(tokens[pos])
    ]

    if not eligible_positions:
        print(c("预热位置之后没有可预测的纯汉字 Token。", "31"))
        sys.exit(1)

    # 命令行传入 --steps 0 或负数时，至少预测 1 步。
    steps = max(1, steps)

    if use_random_start:
        max_start_idx = max(
            0, len(eligible_positions) - min(steps, len(eligible_positions))
        )
        start_idx = random.randint(0, max_start_idx)
    else:
        start_idx = 0

    selected_positions = eligible_positions[start_idx:start_idx + steps]

    k = max(2, args.choices)
    step_plan = [
        (pos, stats.build_candidates(pos, k))
        for pos in selected_positions
    ]

    epoch_losses = []
    epoch = 1
    while True:
        records = run_epoch(stats, step_plan, window_size, epoch)
        actual_k = len(step_plan[0][1])
        mean_loss = print_report(records, actual_k, epoch)
        if mean_loss is not None:
            epoch_losses.append((epoch, mean_loss))

        if len(epoch_losses) >= 2:
            prev_ep, prev_l = epoch_losses[-2]
            curr_ep, curr_l = epoch_losses[-1]
            diff = curr_l - prev_l
            trend = c(f"下降了 {-diff:.4f} ↓", "1;32") if diff < 0 else c(f"上升了 {diff:.4f} ↑", "1;31")
            print(f"  📉 训练曲线变化: Epoch {prev_ep} ({prev_l:.4f}) -> Epoch {curr_ep} ({curr_l:.4f}) [{trend}]")

        again = input("\n是否用同一段文本再来一个 Epoch，体验 Loss 下降过程？(y/N) > ").strip().lower()
        if again not in ("y", "yes"):
            break
        epoch += 1

    print("\n感谢体验！现在你已经亲手体验过真实大模型的分词粒度与自回归推理过程了。")


if __name__ == "__main__":
    main()