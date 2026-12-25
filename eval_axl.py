#!/usr/bin/env python3
"""AXL evaluation harness (general-conversation test set).

What it measures, per condition (= one dictionary dialect):
  encode     Japanese -> AXL by the model.  parse / type / exact / partial / numeric-evaluation scores
             (code-based), plus a judged meaning score on the machine gloss of the model's AXL.
  decode     gold AXL -> Japanese by the model, judged against the original sentence.
  roundtrip  Japanese -> AXL (conversation A) -> Japanese (fresh conversation B, original never shown),
             judged against the original.
and the token cost: Japanese vs AXL per message, spec+examples cost, break-even message count.

Subcommands
  check         3 cheap calls against the server: raw replies, latency, diagnosis (run this first)
  spec          print the system prompt (and its token count) for each condition
  run           run the evaluation -> results.jsonl
  report        results.jsonl -> Markdown report (CIs, paired comparison, per-category, errors)
  audit-export  sample rows for human scoring -> CSV
  audit-agree   agreement (raw, quadratic-weighted kappa) between the LLM judge and the human scores

Model endpoint: any OpenAI-compatible /chat/completions server (llama.cpp server: http://localhost:8080/v1).
`--url mock` (or `mock:0.3` for a 30% error rate) runs everything offline with a deterministic stand-in.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import difflib
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import axl  # noqa: E402
import optimize_roots as opt  # noqa: E402

DATA_DIR = os.path.join(HERE, "eval_data")
TESTSET = os.path.join(DATA_DIR, "testset.jsonl")
FEWSHOT = os.path.join(DATA_DIR, "fewshot.jsonl")
ENT_NAME = {"U1": "私", "U2": "あなた", "U3": "田中さん", "U4": "佐藤さん"}
THRESHOLDS = {"parse": 0.95, "type_viol": 0.05, "sem_rt_full": 0.85}


# ----------------------------------------------------------------------------- io
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- conditions
class Condition:
    """One dictionary dialect. Gold data is written in v0.1 roots and converted per condition."""

    def __init__(self, name, dict_path=None, map_path=None):
        self.name = name
        self.base = axl.Dictionary.load(axl.DEFAULT_DICT)
        self.dict = axl.Dictionary.load(dict_path) if dict_path else self.base
        self.mapping = {}
        if map_path:
            mp = opt.load_dict(map_path)
            if mp["from"] != self.base.hash or mp["to"] != self.dict.hash:
                raise SystemExit(f"{name}: map is {mp['from']}->{mp['to']}, "
                                 f"dictionaries are {self.base.hash}->{self.dict.hash}")
            self.mapping = mp["map"]
        elif self.dict.hash != self.base.hash:
            raise SystemExit(f"{name}: dictionary differs from v0.1, a --map (migration file) is required")

    def convert(self, lines):
        if not self.mapping:
            return list(lines)
        return opt.rewrite_lines(list(lines), self.base, self.dict.hash, self.mapping)


def load_conditions(path):
    if not path:
        return [Condition("v0.1")]
    base = os.path.dirname(os.path.abspath(path))
    conds = []
    for c in opt.load_dict(path):
        rel = lambda p: p if (p is None or os.path.isabs(p)) else os.path.join(base, p)  # noqa: E731
        conds.append(Condition(c["name"], rel(c.get("dict")), rel(c.get("map"))))
    return conds


def item_lines(cond, item):
    ctx = [c["axl"] for c in item.get("ctx", [])]
    lines = cond.convert(ctx + [item["gold"]])
    alts = [cond.convert(ctx + [a])[-1] for a in item.get("alts", [])]
    return lines[:-1], lines[-1], alts


# ----------------------------------------------------------------------------- prompts
GRAMMAR = """\
あなたは AXL(ASCII Compact Language)の翻訳者です。AXL は、述語を先頭に置く前置記法の人工言語です。

## 文の形
  <発話行為><述語><時制> <項1> <項2> ... [@確信度]
- 発話行為(行頭1文字): . 断言 / ? 質問 / ! 命令・依頼 / = 応答(=y はい, =n いいえ, =u わからない) / ~ 仮定
- 述語: 辞書の語根(小文字3文字)。項の数は辞書の /n で決まり、項の順は 主体 → 対象 → 副次項(辞書の説明の A, B, C に対応)。
  末尾の項は省略でき、途中の項を省くときは _ を書く(疑問詞の位置にも _ を使う)。
- 時制(述語の直後に1文字、任意): < 過去 / > 未来 / * 進行中 / ^ 完了。無印は現在・無時制。
- 否定: 述語の前に - を付けると節全体の否定。-1 -2 -3 を付けると、その番号の項だけの否定(「第n項は〜ではない別のもの」)。
- 確信度: 文末に @0〜@9(@9 確信、@5 五分五分、@1 ほぼない)。省略すると @9。
## 項
- 名詞: 語根、または語根+番号(<<kin>>7 = データ7)。名詞:修飾語 で属性を付ける(例 <<oic>>:<<oqb>> = 冷たい水)。
- 修飾語(辞書の「修飾」)は1項の述語としても使える(例 .<<oqb>> <<oic>> = 水は冷たい)。
- 大文字ID(登場人物)、%1(1つ前の文)、%2(2つ前の文)
- 数値 7 / 単位付き 30'ms / 区間 3..7'm / 時点 &2026-11-20 や &2026-11-20T18.30
- 埋め込み節 {述語 項...}(「〜ということ」。節の中に発話行為は書かない)
## 書き方の注意
- 時制記号(< > * ^)は述語の直後に1文字だけ置く。埋め込み節 {} の中でも同じ。例 .<<caa>> U1 {<<cac>>< U4 <<jie>>}
- 「〜た」は過去 <、「〜するだろう」「〜になる」は未来 >、「〜している最中」は *、「〜してしまった・もう〜した(完了の明示)」だけ ^。単なる「〜した」「〜しました」は ^ でなく <。「〜ていた」「〜だった」も過去 < で、否定ではない。時制記号は述語ごとに最大1文字(*< のような併記は誤り)。
- 現在の状態・習慣・一般の事実は無印で、< を付けない(「知っている」「理解している」「恐れている」「投資する」は無印)。命令 ! にも時制を付けない。
- 埋め込み節の時制は、主節ではなく埋め込み内容の時間で決める。内容が過去なら節内述語に <、未来なら > を付け、主節の述語へ移さない。例 .<<cah>> U1 {<<mah>>} ではなく、未来の内容は {<<mah>>> U1 <<mie>>} のように節内に書く。
- 仮定 ~<<lac>> は {条件} {帰結} の2節を必ず書く。節の中に発話行為(. など)は書かず、節内の否定は {-述語 項...}。%1 は1つ前の文の参照専用で、条件節の内容の代わりには使わない(対象の名詞を書く)。条件・帰結は原則無時制で、帰結に「だろう」があるときだけ > を付ける。
- 確信度 @n は節の最後に、前に空白を置いて書く(cid@9 や mie> @9 は誤り)。
- 確信度の目安: @9 確実 / @8 きっと / @6 たぶん・おそらく / @5 半々 / @4 かもしれない / @1 ほとんどない。
- `-` は否定であり、過去ではない。「〜しなかった」は両方書く: .-<<cae>>< U3 <<jid>>。
- 否定の焦点: 番号は述語の項の位置(主語=1、目的語=2)。「私が〜しているのは Y ではない」は主語が私(第1項)で Y が目的語(第2項)なので、Y が人でも -2。例 .-1<<jac>> U4 <<jie>> / .-2<<ead>> U1 <<jid>>
- 発話行為の記号は行頭の1文字だけ。行の途中に . ? ! = ~ は書かない。応答は =y =n =u の3つだけ(=-n は誤り)。
- 命令 ! の第1項は聞き手 U2。項の数は辞書の /n 通りにし、宛先などの項を足さない。否定の命令(「〜しないで」)だけ !-述語 U2(例 !-<<bae>> U2)。通常の命令に - は付けない。
- 述語・名詞・修飾語は辞書の3文字語根をそのまま写す。辞書にない語根や4文字の語根を作らない。意味の近い別語根に置き換えず、辞書の意味と一致する語根を選ぶ。特に2〜3文字目が同じ修飾語は1文字目で意味が決まる: 重要な=<<cqe>>、有用な=<<eqe>>、十分な=<<hqe>>、安定した=<<mqe>>。埋め込み節 {} や命令の中でも同じで、主節の述語に引き寄せられない。例 {<<cqe>> <<jid>>}=規則が重要だ、{<<eqe>> <<jid>>}=規則が有用だ。
- 「かもしれない」「たぶん」などの確信度表現でも発話行為は . (断言)で、? にはしない。
- 疑問詞(何・誰)は、その位置に _ を置く。末尾の空項は書かない。例 ?<<cad>> _ <<jid>>
- 文脈や条件節から指すものが特定できる項は、省略せずに書く。例:条件が成り立ったことへの満足は {<<eag>> U1 <<jie>>} のように対象を書く。指すものが特定できない項だけ省略する。
- 埋め込み節は {述語 項...}。修飾語もそのまま述語として入れる: {<<aqb>> <<jid>>}
- 修飾語を名詞に付けるときは `:` を使い、順は 名詞:修飾語(<<oic>>:<<oqb>>、<<dia>>:<<aqa>>)。逆順や並置は誤り。
- d 系(言う・尋ねる・答える・命じる・約束する・通知する・説明する)の項はすべて 話し手, 宛先, 内容 の順。宛先を言わないときは _ を置く。ただし命令 ! の d 系では宛先は話し手 U1 で、「私に」がなくても _ にしない。例 !<<dai>> U2 U1 <<jid>>=規則を説明してください。
- 「だろう」「ようだ」だけでは確信度を付けない(時制 > だけ)。「たぶん」「きっと」「かもしれない」などの副詞があるときだけ @n を付ける。
- 「可能性がほとんどない」「確率は半々だ」は、内側の命題を - なしで書き、@n で表す。埋め込み節にはしない。内側の時制(未来なら >)は残す。例 .<<haj>>> <<pib>> @1(価格が減少する可能性はほとんどない)
- 算術 <<hab>> <<had>> <<hae>> <<haf>> は第1項が結果。 .<<hab>> 和 加数 加数 / .<<had>> 差 被減数 減数 / .<<hae>> 積 乗数 乗数 / .<<haf>> 商 被除数 除数。演算子は日本語の言い方で決める: 「足す」は<<hab>>、「かける」は<<hae>>。例 3足す7は10だ=.<<hab>> 10 3 7、3かける7は21だ=.<<hae>> 21 3 7。日本語に単位がなければ、結果の数値にも単位を付けない。
- 時間・順序の前後は <<gab>>(先行する)、数量の大小は <<haa>>(より小さい)。
- 支払い <<pac>> は 払う人, 金額, 受取人 の順。
## 登場人物
U1=私(話し手), U2=あなた(聞き手), U3=田中さん, U4=佐藤さん
"""


def render_grammar(cond):
    """Examples in the grammar text use v0.1 roots; show them in the condition's own roots."""
    return re.sub(r"<<([a-z]{3})>>", lambda m: cond.mapping.get(m.group(1), m.group(1)), GRAMMAR)


def dict_listing(d):
    domains = d.meta.get("domains", {})
    by = defaultdict(lambda: {"P": [], "N": [], "M": []})
    for w in sorted(d.words.values(), key=lambda w: w["root"]):
        by[w["domain"]][w["pos"]].append(w)
    lines = ["## 辞書(語根/項数 意味)"]
    for dom in sorted(by):
        lines.append(f"[{dom}] {domains.get(dom, {}).get('ja', dom)}")
        for pos, label in (("P", "述語"), ("N", "名詞"), ("M", "修飾")):
            ws = by[dom][pos]
            if ws:
                items = ([f"{w['root']}/{w['arity']} {w['gloss_ja']}" for w in ws] if pos == "P"
                         else [f"{w['root']} {w['gloss_ja']}" for w in ws])
                lines.append(f"  {label}: " + " | ".join(items))
    return "\n".join(lines)


def format_shots(task, shots, cond):
    out = ["## 例"]
    for ex in shots:
        ctx_lines, gold, _ = item_lines(cond, ex)
        if ex.get("ctx"):
            out.append("これまでの会話:")
            for c, a in zip(ex["ctx"], ctx_lines):
                out.append(f"  日本語: {c['ja']}\n  AXL: {a}")
        out.append(f"日本語: {ex['ja']}\nAXL: {gold}" if task == "encode" else f"AXL: {gold}\n日本語: {ex['ja']}")
        out.append("")
    return "\n".join(out)


def system_prompt(cond, task, shots):
    units = "## 単位\n" + " ".join(sorted(axl.UNITS)) + "\n"
    if task == "encode":
        tail = ("## 出力\n与えられた日本語を AXL に翻訳し、AXL の1行だけを出力します。"
                "説明、引用符、コードブロックは書きません。")
    else:
        tail = ("## 出力\n与えられた AXL を自然な日本語の1文(または短い応答)に訳し、日本語だけを出力します。"
                "説明は書きません。U1〜U4 は登場人物の名前で言い換えます。")
    return f"# タスク: {task}\n{render_grammar(cond)}{units}\n{dict_listing(cond.dict)}\n\n{format_shots(task, shots, cond)}\n{tail}"


def _ctx_block(item, ctx_lines):
    if not item.get("ctx"):
        return ""
    rows = [f"  日本語: {c['ja']}\n  AXL: {a}" for c, a in zip(item["ctx"], ctx_lines)]
    return "これまでの会話:\n" + "\n".join(rows) + "\n\n"


def encode_messages(sys_enc, item, ctx_lines):
    user = (_ctx_block(item, ctx_lines) +
            "次の日本語を AXL に翻訳してください。AXL の1行だけを出力します。\n日本語: " + item["ja"])
    return [{"role": "system", "content": sys_enc}, {"role": "user", "content": user}]


def decode_messages(sys_dec, item, ctx_lines, axl_line):
    user = (_ctx_block(item, ctx_lines) +
            "次の AXL を日本語に訳してください。日本語だけを出力します。\nAXL: " + axl_line)
    return [{"role": "system", "content": sys_dec}, {"role": "user", "content": user}]


JUDGE_SYSTEM = """\
# タスク: judge
あなたは翻訳の採点者です。元の日本語文(ORIGINAL)と、別の経路で得た日本語(CANDIDATE)を比べ、意味が保たれているかを採点します。
CANDIDATE の時制は述語の活用で表される(「〜した」過去、「〜ている」進行中、「〜してしまった」完了、「〜だろう」未来、辞書形は現在)。活用できない述語だけ (過去)(未来)(進行中)(完了) の注記が付く。
「…ということはない」は否定、「(疑問詞)」は何・誰を尋ねる位置、「(未指定)」は省略された項、「[n文前]」は直前の文を指す語です。
確信度の対応: 9 確実 / 8 きっと / 6 たぶん・おそらく / 5 半々 / 4 かもしれない / 1 ほとんどない。原文の副詞が対応する数字と合っていれば、同じ意味とみなします。
時制の対応: (完了)=「〜してしまった」「〜し終えた」/(進行中)=「〜している最中」「〜ている」/(過去)=「〜た」「〜ていた」/(未来)=「〜だろう」。
比較の「大きい」「小さい」は、重さ・長さ・時間などの大小も表します。原文に出てこない省略項(「(未指定)」)や、尋ねる内容の節(「…を尋ねる」)の「〜かどうか」の意味は、減点しません。
時制の注記も活用もない辞書形(「理解する」「信頼する」)は現在で、「〜している」「〜する」の両方を表す。原文が「〜ている」の状態でも、時制の食い違いとはみなさない。
【命令】は「〜してください」などの丁寧な依頼も含む。丁寧さの度合いは減点しない。
「(Xではない別のもの)…(第N項の否定)」は、第N項が X ではないこと(「…のは X ではない」「X を…のではない」)を表す。原文が同じ項の否定なら、同じ意味とみなす。
「思う」「考える」「信じる」などの思考・信念の動詞は、確信度の指定がなければ、近い意味として許容する。
【仮定】の「AならばB」は「AであればB」と同じ。「安価だ」は「安い」と同じ。条件の述語の言い回しの違いは減点しない。
CANDIDATE は直訳調でぎこちなかったり、【断言】【質問】【命令】【応答】【仮定】のような発話行為の印や、(確信度n)、(過去) のような注記を含むことがあります。文体は無視し、意味だけを見ます:
誰が・何を・どうしたか、否定、時制、発話行為(断言・質問・命令・応答・仮定)、確信度、数量。
- 2: 同じ意味
- 1: 大筋は同じだが、重要な要素が欠ける、またはずれている
- 0: 意味が違う、または判定できない
出力は、1行目に `SCORE: n` だけ、2行目に理由を一文で書きます。"""


_DECOR = re.compile(r"^(?:[-*•>]+\s+|\d+[.)]\s+)")


def extract_axl(text):
    """First AXL line in a model reply; tolerates fences, bullets, bold, `AXL:` labels and inline code."""
    if not text:
        return None
    t = re.sub(r"```[a-zA-Z]*", "", text)
    for line in t.splitlines():
        line = _DECOR.sub("", line.strip()).replace("**", "").strip().strip("`").strip()
        line = re.sub(r"^(?:AXL|axl)\s*[:：]\s*", "", line).strip().strip("`").strip()
        if line and line[0] in ".?!=~#":
            return line
    m = re.search(r"`([.?!=~#][^`\n]*)`", t)
    return m.group(1).strip() if m else None


_THINK_MARKUP = (("<think>", "</think>"), ("<|channel>thought", "<channel|>"))


def strip_reasoning(text):
    """Remove a reasoning model's visible thinking (<think> or Gemma's <|channel>thought), keeping the answer."""
    t = text
    for a, b in _THINK_MARKUP:
        t = re.sub(re.escape(a) + r".*?" + re.escape(b), "", t, flags=re.S)
        t = re.sub(re.escape(a) + r".*\Z", "", t, flags=re.S)   # never closed: the budget ran out while thinking
        t = re.sub(r"\A.*?" + re.escape(b), "", t, flags=re.S)  # opening marker was part of the prompt template
    return t.strip()


def entities_to_names(text):
    return re.sub(r"U[1-4]", lambda m: ENT_NAME[m.group()], text)


# ----------------------------------------------------------------------------- model clients
class Cache:
    def __init__(self, path):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        if path and os.path.exists(path):
            for row in read_jsonl(path):
                self.data[row["k"]] = row["v"]

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")


class ChatClient:
    def __init__(self, base_url, model, api_key=None, temperature=0.0, max_tokens=400,
                 timeout=300, retries=4, cache=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key = model, api_key
        self.temperature, self.max_tokens = temperature, max_tokens
        self.timeout, self.retries, self.cache = timeout, retries, cache
        self.calls = 0

    def chat(self, messages, run=0):
        key = hashlib.sha256(json.dumps([self.model, self.temperature, self.max_tokens, run, messages],
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return {**hit, "cached": True}
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "seed": run}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                usage = data.get("usage") or {}
                res = {"text": strip_reasoning(data["choices"][0]["message"]["content"] or ""),
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "completion_tokens": usage.get("completion_tokens")}
                self.calls += 1
                if self.cache is not None:
                    self.cache.put(key, res)
                return {**res, "cached": False}
            except urllib.error.HTTPError as e:
                last = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            time.sleep(2 ** attempt)
        raise RuntimeError(f"request failed after {self.retries} attempts: {last}")


class MockClient:
    """Deterministic stand-in for the model (offline dry runs and tests). Not a quality measurement."""

    def __init__(self, cond, items, err=0.0, seed=0):
        self.cond, self.err, self.seed = cond, err, seed
        self.by_ja = {it["ja"]: it for it in items}
        self.calls = 0

    def chat(self, messages, run=0):
        system, user = messages[0]["content"], messages[-1]["content"]
        task = re.match(r"# タスク: (\w+)", system).group(1)
        text = {"encode": self._encode, "decode": self._decode, "judge": self._judge}[task](user, run)
        return {"text": text, "prompt_tokens": None, "completion_tokens": None, "cached": False}

    def _encode(self, user, run):
        ja = re.findall(r"^日本語: (.*)$", user, re.M)[-1]
        item = self.by_ja[ja]
        _, gold, _ = item_lines(self.cond, item)
        rng = random.Random(f"{self.seed}:{run}:{ja}")
        if rng.random() >= self.err:
            return gold
        k = rng.randrange(3)
        if k == 0 and re.search(r"U[12]", gold):
            return re.sub(r"U[12]", lambda m: "U2" if m.group() == "U1" else "U1", gold)
        if k <= 1:
            rest = gold[1:]
            return gold[0] + (rest[1:] if rest.startswith("-") else "-" + rest)
        return ".zzz " + gold[1:]

    def _decode(self, user, run):
        lines = re.findall(r"^\s*AXL: (.*)$", user, re.M)
        doc = axl.Document(self.cond.dict)
        try:
            for l in lines[:-1]:
                doc.feed(l)
            r = doc.feed(lines[-1])
            return entities_to_names(axl.decode(doc, r, "ja"))
        except axl.AXLError:
            return "わかりません"

    def _judge(self, user, run):
        orig = re.search(r"^ORIGINAL: (.*)$", user, re.M).group(1)
        cand = re.search(r"^CANDIDATE: (.*)$", user, re.M).group(1)
        a, b = set(orig), set(cand)
        j = len(a & b) / max(1, len(a | b))
        return f"SCORE: {2 if j >= 0.3 else 1 if j >= 0.15 else 0}\nmock judge"


def make_clients(args, cond, items, cache):
    if args.url.startswith("mock"):
        err = float(args.url.split(":", 1)[1]) if ":" in args.url else 0.0
        m = MockClient(cond, items, err, args.seed)
        return m, (None if args.no_judge else m)
    key = args.api_key or os.environ.get("AXL_EVAL_API_KEY")
    model = ChatClient(args.url, args.model, key, args.temperature, args.max_tokens, cache=cache)
    judge = None
    if not args.no_judge:
        judge = ChatClient(args.judge_url or args.url, args.judge_model or args.model, key, 0.0,
                           args.judge_max_tokens, cache=cache)
    return model, judge


# ----------------------------------------------------------------------------- scoring
def term_key(t, conf=True):
    k = t.kind
    if k == "empty":
        base = ("_",)
    elif k == "noun":
        base = (k, t.root, t.idx or "")
    elif k in ("ent", "var", "ref"):
        base = (k, t.raw)
    elif k in ("num", "qty"):
        base = (k, float(t.lo) if t.lo is not None else None, float(t.hi) if t.hi is not None else None,
                t.unit, t.interval)
    elif k == "time":
        base = (k, t.lo, t.hi, t.interval)
    elif k == "embed":
        base = (k, clause_key(t.clause, conf))
    else:
        base = (k, tuple(term_key(x, conf) for x in t.items))
    return base + (t.attr,)


def clause_key(c, conf=True):
    return (c.act, c.neg, c.root, c.tense, (9 if c.conf is None else c.conf) if conf else None,
            tuple(term_key(a, conf) for a in c.args))


EMPTY_KEY = ("_", None)


def top_conf(c):
    return 9 if c.conf is None else c.conf


def parse_with_ctx(cond, ctx_lines, line):
    doc = axl.Document(cond.dict)
    for l in ctx_lines:
        doc.feed(l)
    return doc, doc.feed(line)


def score_encode(cond, item, ctx_lines, golds, out_text):
    """Returns (metrics dict, doc, parsed result)."""
    m = {"axl": None, "parse": False, "type_ok": False, "exact": False, "relaxed": False, "pred": False,
         "act": False, "neg": False, "tense": False, "conf": False, "args": 0.0, "eval": None, "err": None}
    cand = extract_axl(out_text)
    m["axl"] = cand
    m["clean"] = bool(cand) and cand == out_text.strip()  # the reply was exactly one AXL line, as instructed
    if not cand:
        m["err"] = "no_axl"
        return m, None, None
    try:
        doc, r = parse_with_ctx(cond, ctx_lines, cand)
    except axl.AXLError as e:
        m["err"] = str(e)
        return m, None, None
    if not isinstance(r, (axl.Clause, axl.Response)):
        m["err"] = "meta_line"
        return m, None, None
    m["parse"] = True
    gold_results = [parse_with_ctx(cond, ctx_lines, g)[1] for g in golds]
    if isinstance(r, axl.Response):
        m["type_ok"] = True
        ok = any(isinstance(g, axl.Response) and g.value == r.value for g in gold_results)
        m.update(exact=ok, relaxed=ok, pred=ok, act=ok, neg=ok, tense=ok, conf=ok, args=1.0 if ok else 0.0)
        return m, doc, r
    m["type_ok"] = not doc.type_issues(r)
    clauses = [g for g in gold_results if isinstance(g, axl.Clause)]
    key = clause_key(r)
    m["exact"] = any(key == clause_key(g) for g in clauses)
    m["relaxed"] = any(clause_key(r, False) == clause_key(g, False) and abs(top_conf(r) - top_conf(g)) <= 1
                       for g in clauses)
    best, best_s = None, -1.0
    for g in clauses:
        ca, ga = [term_key(a) for a in r.args], [term_key(a) for a in g.args]
        # slots empty on both sides are not evidence of a match: score only the slots either side fills
        pairs = [(x, y) for x, y in itertools.zip_longest(ca, ga, fillvalue=EMPTY_KEY) if not (x == y == EMPTY_KEY)]
        s = {"pred": r.root == g.root, "act": r.act == g.act, "neg": r.neg == g.neg, "tense": r.tense == g.tense,
             "conf": top_conf(r) == top_conf(g),
             "args": sum(1 for x, y in pairs if x == y) / len(pairs) if pairs else 1.0}
        score = s["pred"] * 2 + s["args"]
        if score > best_s:
            best, best_s = s, score
    if best:
        m.update(best)
    if item.get("eval"):
        try:
            m["eval"] = doc.evaluate(r) is True
        except axl.AXLError:
            m["eval"] = False
    return m, doc, r


def judge_score(judge, item, candidate):
    ctx = "\n".join(f"- {c['ja']}" for c in item.get("ctx", []))
    ents = ", ".join(f"{k}={v}" for k, v in ENT_NAME.items())
    user = ((f"直前の会話:\n{ctx}\n" if ctx else "") + f"登場人物: {ents}\n"
            f"ORIGINAL: {item['ja']}\nCANDIDATE: {candidate}")
    out = judge.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}], run=0)
    m = re.search(r"SCORE\s*[:：]\s*([012])", out["text"])
    lines = out["text"].strip().splitlines()
    return {"score": int(m.group(1)) if m else None, "text": candidate,
            "reason": lines[1].strip() if len(lines) > 1 else ""}


def _usage(acc, res):
    for k, f in (("prompt", "prompt_tokens"), ("completion", "completion_tokens")):
        if res.get(f):
            acc[k] += res[f]


def evaluate_item(cond, sys_enc, sys_dec, item, run, model, judge, tasks):
    ctx_lines, gold, alts = item_lines(cond, item)
    usage = {"prompt": 0, "completion": 0}
    rec = {"cond": cond.name, "dict_hash": cond.dict.hash, "id": item["id"], "run": run,
           "category": item["category"], "ja": item["ja"], "gold": gold, "has_eval": bool(item.get("eval"))}
    out = model.chat(encode_messages(sys_enc, item, ctx_lines), run=run)
    _usage(usage, out)
    enc, doc, r = score_encode(cond, item, ctx_lines, [gold] + alts, out["text"])
    enc["raw"] = out["text"]
    rec["enc"] = enc
    if judge is not None and "encode" in tasks:
        if r is not None:
            rec["sem_enc"] = judge_score(judge, item, entities_to_names(axl.decode(doc, r, "ja")))
        else:
            rec["sem_enc"] = {"score": 0, "text": "", "reason": "parse failure"}
    if "decode" in tasks:
        d = model.chat(decode_messages(sys_dec, item, ctx_lines, gold), run=run)
        _usage(usage, d)
        rec["dec"] = {"text": d["text"].strip()}
        if judge is not None:
            rec["sem_dec"] = judge_score(judge, item, rec["dec"]["text"])
    if "roundtrip" in tasks:
        if r is not None:
            d = model.chat(decode_messages(sys_dec, item, ctx_lines, enc["axl"]), run=run)
            _usage(usage, d)
            rec["rt"] = {"text": d["text"].strip()}
            if judge is not None:
                rec["sem_rt"] = judge_score(judge, item, rec["rt"]["text"])
        else:
            rec["rt"] = {"text": ""}
            if judge is not None:
                rec["sem_rt"] = {"score": 0, "text": "", "reason": "encode failed"}
    rec["usage"] = usage
    return rec


# ----------------------------------------------------------------------------- run
def select_items(args):
    items = read_jsonl(args.testset)
    if args.categories:
        keep = set(args.categories.split(","))
        items = [i for i in items if i["category"] in keep]
    if args.limit:
        items = items[: args.limit]
    return items


def cmd_run(args):
    tasks = set(args.tasks.split(","))
    if "roundtrip" in tasks and "encode" not in tasks:
        tasks.add("encode")
    items = select_items(args)
    shots = read_jsonl(args.fewshot)[: args.shots]
    conds = load_conditions(args.conditions)
    if args.runs > 1 and args.temperature == 0 and not args.url.startswith("mock"):
        print("warning: --runs > 1 with temperature 0 repeats identical answers; "
              "set --temperature 0.3 or more to measure run-to-run variance", file=sys.stderr)
    cache = Cache(args.cache) if args.cache else None
    jobs, prompts = [], {}
    for cond in conds:
        prompts[cond.name] = (system_prompt(cond, "encode", shots), system_prompt(cond, "decode", shots))
        model, judge = make_clients(args, cond, items, cache)
        for item in items:
            for run in range(args.runs):
                jobs.append((cond, item, run, model, judge))
    print(f"{len(conds)} condition(s) x {len(items)} items x {args.runs} run(s) = {len(jobs)} jobs, "
          f"tasks={sorted(tasks)}, shots={len(shots)}", flush=True)
    t0, done, failed = time.time(), 0, 0
    with cf.ThreadPoolExecutor(args.workers) as ex, open(args.out, "w", encoding="utf-8") as fout:
        futs = {ex.submit(evaluate_item, c, *prompts[c.name], it, run, mo, ju, tasks): (c.name, it["id"], run)
                for c, it, run, mo, ju in jobs}
        for fut in cf.as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # keep going: one failed request must not lose the others
                failed += 1
                print(f"  failed {futs[fut]}: {e}", file=sys.stderr)
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done: {done} ok, {failed} failed -> {args.out}  ({time.time() - t0:.0f}s)")
    if failed:
        print("re-run the same command: --cache makes finished requests free", file=sys.stderr)


# ----------------------------------------------------------------------------- statistics
def boot_ci(vals, n=2000, seed=1):
    vals = list(vals)
    if not vals:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (vals[0], vals[0])
    rng, k = random.Random(seed), len(vals)
    means = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_boot_diff(a, b, n=2000, seed=1):
    """a, b: dict item -> value. Returns (mean diff b-a, lo, hi) over the shared items."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return (float("nan"),) * 3
    diffs = [b[i] - a[i] for i in ids]
    lo, hi = boot_ci(diffs, n, seed)
    return statistics.mean(diffs), lo, hi


def mcnemar_exact(a, b):
    """a, b: dict item -> bool. Two-sided exact McNemar p over the shared items; returns (n01, n10, p)."""
    ids = set(a) & set(b)
    n01 = sum(1 for i in ids if not a[i] and b[i])
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    p = 2 * sum(math.comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def qw_kappa(pairs, k=3):
    """Quadratic-weighted kappa for ordinal labels 0..k-1."""
    if not pairs:
        return float("nan")
    n = len(pairs)
    obs = [[0] * k for _ in range(k)]
    for x, y in pairs:
        obs[x][y] += 1
    rows = [sum(r) for r in obs]
    cols = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j] / n
            den += w * rows[i] * cols[j] / n ** 2
    return 1.0 if den == 0 else 1 - num / den


# ----------------------------------------------------------------------------- report
def _sem(key, pred):
    def g(r):
        s = r.get(key)
        if s is None or s.get("score") is None:
            return None
        return float(pred(s["score"]))
    return g


METRICS = [
    ("parse", "構文成功率", lambda r: float(r["enc"]["parse"])),
    ("type_viol", "型違反率(構文成功のうち)", lambda r: (0.0 if r["enc"]["type_ok"] else 1.0) if r["enc"]["parse"] else None),
    ("clean", "出力形式(AXL 1行のみ)", lambda r: None if "clean" not in r["enc"] else float(r["enc"]["clean"])),
    ("exact", "厳密一致率", lambda r: float(r["enc"]["exact"])),
    ("relaxed", "緩い一致率(確信度±1)", lambda r: float(r["enc"]["relaxed"])),
    ("pred", "述語一致率", lambda r: float(r["enc"]["pred"])),
    ("args", "項の一致(平均)", lambda r: r["enc"]["args"]),
    ("eval", "数値・時間の評価が真(該当文)", lambda r: None if r["enc"].get("eval") is None else float(r["enc"]["eval"])),
    ("sem_enc_full", "符号化の意味保存率(2点)", _sem("sem_enc", lambda s: s == 2)),
    ("sem_enc_adj", "符号化の意味保存率(厳密一致は満点扱い・他は判定員)",
     lambda r: 1.0 if r["enc"]["exact"] else _sem("sem_enc", lambda s: s == 2)(r)),
    ("sem_dec_full", "復号の意味保存率(2点)", _sem("sem_dec", lambda s: s == 2)),
    ("sem_rt_full", "往復の意味保存率(2点)", _sem("sem_rt", lambda s: s == 2)),
    ("sem_rt_ok", "往復の許容率(1点以上)", _sem("sem_rt", lambda s: s >= 1)),
]
GETTER = {k: g for k, _, g in METRICS}
LABEL = {k: l for k, l, _ in METRICS}


def per_item(records, cond, getter):
    acc = defaultdict(list)
    for r in records:
        if r["cond"] == cond:
            v = getter(r)
            if v is not None:
                acc[r["id"]].append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def pct(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def cell(vals):
    if not vals:
        return "-"
    m = statistics.mean(vals.values())
    lo, hi = boot_ci(vals.values())
    return f"{pct(m)} [{100 * lo:.0f}–{100 * hi:.0f}]"


def build_report(records, conds_by_name, backend, shots_n, testset, fewshot, thresholds):
    order = []
    for r in records:
        if r["cond"] not in order:
            order.append(r["cond"])
    n_items = len({r["id"] for r in records})
    sec = [0]

    def H(title):
        sec[0] += 1
        return f"## {sec[0]}. {title}"

    L = ["# AXL 評価レポート(一般会話)", "",
         f"- 条件: {', '.join(order)}  /  テスト文: {n_items} 件  /  試行: {len(records)} 件",
         "- 括弧内は項目をリサンプリングした 95% ブートストラップ信頼区間(%)", ""]

    # --- main table
    shown = [k for k, _, _ in METRICS if any(per_item(records, c, GETTER[k]) for c in order)]
    L += [H("主要指標"), "", "| 指標 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    vals = {(k, c): per_item(records, c, GETTER[k]) for k in shown for c in order}
    for k in shown:
        L.append(f"| {LABEL[k]} | " + " | ".join(cell(vals[(k, c)]) for c in order) + " |")
    judged = {c: sum(1 for r in records if r["cond"] == c and any(
        (r.get(s) or {}).get("score") is None and s in r for s in ("sem_enc", "sem_dec", "sem_rt"))) for c in order}
    if any(judged.values()):
        L += ["", "判定員が採点を返せなかった件数: " + ", ".join(f"{c}={n}" for c, n in judged.items() if n),
              "→ 判定員の応答が空か形式違反です。`check` で確認し、思考つきモデルなら --judge-max-tokens を増やしてください。"]
    use = [r for r in records if r.get("usage")]
    if any(r["usage"]["prompt"] for r in use):
        L += ["", "API の使用量(モデル呼び出しのみ、入力/出力トークン): " + ", ".join(
            f"{c}={sum(r['usage']['prompt'] for r in use if r['cond'] == c)}/"
            f"{sum(r['usage']['completion'] for r in use if r['cond'] == c)}" for c in order)]

    # --- thresholds
    L += ["", H("合格基準"), "", "| 条件 | " + " | ".join(
        f"{LABEL[k]} ({'≤' if k == 'type_viol' else '≥'}{100 * t:.0f}%)" for k, t in thresholds.items()) + " | 判定 |",
        "|---|" + "---|" * (len(thresholds) + 1)]
    for c in order:
        cells, ok_all, any_val = [], True, False
        for k, t in thresholds.items():
            v = vals.get((k, c)) or per_item(records, c, GETTER[k])
            if not v:
                cells.append("-")
                continue
            any_val = True
            m = statistics.mean(v.values())
            ok = m <= t if k == "type_viol" else m >= t
            ok_all &= ok
            cells.append(("✓ " if ok else "✗ ") + pct(m))
        L.append(f"| {c} | " + " | ".join(cells) + f" | {'合格' if ok_all and any_val else '不合格' if any_val else '-'} |")
    L += ["", "合格基準は仮置きです。最初のベースラインを見て決め直してください。"]

    # --- paired
    if len(order) > 1:
        base = order[0]
        L += ["", H(f"条件の対応比較({base} を基準)"), "",
              "| 条件 | 指標 | 差(条件−基準) | 95%CI | McNemar p | 基準だけ正/条件だけ正 |", "|---|---|---|---|---|---|"]
        for c in order[1:]:
            for k in ("exact", "sem_rt_full", "sem_enc_full", "parse"):
                a, b = per_item(records, base, GETTER[k]), per_item(records, c, GETTER[k])
                if not a or not b:
                    continue
                d, lo, hi = paired_boot_diff(a, b)
                n01, n10, p = mcnemar_exact({i: v >= 0.5 for i, v in a.items()}, {i: v >= 0.5 for i, v in b.items()})
                L.append(f"| {c} | {LABEL[k]} | {100 * d:+.1f}pt | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3f} | {n10}/{n01} |")
        L += ["", "CI が 0 をまたぐ差は「差を検出できなかった」であり、「同等」の証明ではありません。"
              f"{n_items} 件では約 ±9 ポイントより小さい差は検出しにくいです。"]

    # --- categories
    cats = sorted({r["category"] for r in records})
    L += ["", H("カテゴリ別の厳密一致率"), "", "| カテゴリ | 件数 | " + " | ".join(order) + " |",
          "|---|---|" + "---|" * len(order)]
    for cat in cats:
        n = len({r["id"] for r in records if r["category"] == cat})
        row = []
        for c in order:
            v = per_item([r for r in records if r["category"] == cat], c, GETTER["exact"])
            row.append(pct(statistics.mean(v.values())) if v else "-")
        L.append(f"| {cat} | {n} | " + " | ".join(row) + " |")

    # --- tokens
    if backend is not None:
        L += ["", H(f"トークン効率(`{backend.name}`)"), "",
              "| 条件 | 仕様+例 | 日本語/文 | AXL/文 | 削減/文 | 損益分岐(メッセージ数) |", "|---|---|---|---|---|---|"]
        shots = fewshot[:shots_n]
        for c in order:
            cond = conds_by_name.get(c)
            if cond is None:
                continue
            spec = backend.count(system_prompt(cond, "encode", shots))
            ja = [backend.count(it["ja"]) for it in testset]
            ax = [backend.count(item_lines(cond, it)[1]) for it in testset]
            save = statistics.mean(ja) - statistics.mean(ax)
            be = f"{spec / save:.0f}" if save > 0 else "なし(AXL の方が長い)"
            L.append(f"| {c} | {spec} | {statistics.mean(ja):.1f} | {statistics.mean(ax):.1f} | {save:+.1f} | {be} |")
        L += ["", "損益分岐 = 仕様+例のトークン ÷ 1文あたりの削減。プロンプトキャッシュが効く環境では仕様のコストがほぼ 0 です。"
              "その場合は削減/文がそのまま効きます。"]

    # --- errors
    L += ["", H("誤りの例(厳密一致しなかったもの)"), ""]
    for c in order:
        bad = [r for r in records if r["cond"] == c and not r["enc"]["exact"] and r["run"] == 0][:8]
        if not bad:
            L += [f"### {c}", "", "なし(最初の試行はすべて厳密一致)", ""]
            continue
        L += [f"### {c}", "", "| id | 日本語 | 正解 | モデル | エラー |", "|---|---|---|---|---|"]
        for r in bad:
            L.append(f"| {r['id']} | {r['ja']} | `{r['gold']}` | `{r['enc']['axl'] or ''}` | {r['enc']['err'] or ''} |")
        L.append("")
    return "\n".join(L) + "\n"


def cmd_report(args):
    records = []
    for p in args.results:
        records += read_jsonl(p)
    if not records:
        raise SystemExit("no records")
    conds = {c.name: c for c in load_conditions(args.conditions)}
    backend = opt.make_backend(args.tokenizer) if args.tokenizer else None
    th = dict(THRESHOLDS)
    for kv in args.threshold or []:
        k, v = kv.split("=")
        th[k] = float(v)
    text = build_report(records, conds, backend, args.shots, read_jsonl(args.testset), read_jsonl(args.fewshot), th)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.output}")
    print(text)


def cmd_spec(args):
    shots = read_jsonl(args.fewshot)[: args.shots]
    backend = opt.make_backend(args.tokenizer) if args.tokenizer else None
    for cond in load_conditions(args.conditions):
        text = system_prompt(cond, args.task, shots)
        print(f"===== {cond.name}  chars={len(text)}" + (f"  tokens={backend.count(text)}" if backend else "") + " =====")
        if not args.quiet:
            print(text)


# ----------------------------------------------------------------------------- human audit
def cmd_audit_export(args):
    records = [r for r in read_jsonl(args.results) if r.get("sem_rt") and r["sem_rt"].get("score") is not None]
    rng = random.Random(args.seed)
    rng.shuffle(records)
    rows = records[: args.n]
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "cond", "run", "original_ja", "model_axl", "roundtrip_ja", "judge_score", "human_score", "note"])
        for r in rows:
            w.writerow([r["id"], r["cond"], r["run"], r["ja"], r["enc"]["axl"] or "", r["rt"]["text"],
                        r["sem_rt"]["score"], "", ""])
    print(f"wrote {len(rows)} rows -> {args.output}  (fill human_score with 0/1/2; the judge column is for later)")


def cmd_audit_agree(args):
    with open(args.csv, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human_score"].strip() in ("0", "1", "2")]
    pairs = [(int(r["judge_score"]), int(r["human_score"])) for r in rows]
    if not pairs:
        raise SystemExit("no rows with human_score filled")
    agree = sum(1 for a, b in pairs if a == b) / len(pairs)
    near = sum(1 for a, b in pairs if abs(a - b) <= 1) / len(pairs)
    print(f"n={len(pairs)}  exact agreement {pct(agree)}  within 1 point {pct(near)}  "
          f"quadratic-weighted kappa {qw_kappa(pairs):.2f}")
    print("rows: judge, columns: human")
    for j in range(3):
        print(f"  judge {j}: " + "  ".join(f"{sum(1 for a, b in pairs if a == j and b == h):3d}" for h in range(3)))
    jm = statistics.mean(a for a, _ in pairs)
    hm = statistics.mean(b for _, b in pairs)
    print(f"mean score  judge {jm:.2f}  human {hm:.2f}  ({'judge is lenient' if jm > hm + 0.1 else 'judge is strict' if jm < hm - 0.1 else 'similar'})")


# ----------------------------------------------------------------------------- check
def http_json(url, payload=None, key=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers=headers, method="POST" if payload is not None else "GET")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t0


def show_reply(label, data, secs):
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    extras = {k: v for k, v in msg.items() if k not in ("role", "content") and isinstance(v, str) and v}
    comp = usage.get("completion_tokens")
    speed = f"  ({comp / secs:.1f} tok/s)" if comp and secs > 0 else ""
    print(f"--- {label} ---")
    print(f"所要 {secs:.1f}s  finish_reason={ch.get('finish_reason')}  "
          f"prompt_tokens={usage.get('prompt_tokens')}  completion_tokens={comp}{speed}")
    for k, v in extras.items():
        print(f"{k}: {len(v)} 文字  先頭: {v[:120]!r}")
    print(f"content: {len(content)} 文字  {content[:300]!r}")
    return {"content": content, "extras": extras, "finish": ch.get("finish_reason"), "usage": usage, "secs": secs}

def cmd_rejudge(args):
    """Re-score existing encodings with the current decoder, judge prompt and testset (no encode calls)."""
    recs = read_jsonl(args.results)
    conds = {c.name: c for c in load_conditions(args.conditions)}
    items = {i["id"]: i for i in read_jsonl(args.testset)}
    key = args.api_key or os.environ.get("AXL_EVAL_API_KEY")
    judge = ChatClient(args.url, args.model, key, 0.0, args.judge_max_tokens,
                       cache=Cache(args.cache) if args.cache else None)

    def one(r):
        cond, item = conds[r["cond"]], items[r["id"]]
        ctx_lines, gold, alts = item_lines(cond, item)
        raw = r["enc"]["raw"]
        enc, doc, res = score_encode(cond, item, ctx_lines, [gold] + alts, raw)
        enc["raw"] = raw
        r["enc"], r["gold"] = enc, gold
        if res is not None:
            r["sem_enc"] = judge_score(judge, item, entities_to_names(axl.decode(doc, res, "ja")))
        else:
            r["sem_enc"] = {"score": 0, "text": "", "reason": "parse failure"}
        return r

    with cf.ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(one, recs))
    write_jsonl(args.out, out)
    print(f"rejudged {len(out)} records -> {args.out}")

def cmd_check(args):
    """Three cheap calls (2 encode + 1 judge) that show the raw replies, the latency and what is wrong."""
    key = args.api_key or os.environ.get("AXL_EVAL_API_KEY")
    base = args.url.rstrip("/")
    notes = []
    try:
        models, _ = http_json(base + "/models", key=key, timeout=30)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"GET {base}/models に失敗しました: {e}\nサーバが起動しているか、URL・ポート・認証を確認してください。")
    ids = [m.get("id") for m in models.get("data", [])]
    print(f"GET /models: {len(ids)} 件 {ids[:8]}")
    if args.model not in ids:
        notes.append(f"--model {args.model!r} が /models の一覧にありません(一覧の id を正確に指定してください)。")
    cond = Condition("v0.1")
    shots = read_jsonl(args.fewshot)[: args.shots]
    sys_enc = system_prompt(cond, "encode", shots)
    enc = []
    for it in read_jsonl(args.testset)[:2]:
        ctx, gold, _ = item_lines(cond, it)
        payload = {"model": args.model, "messages": encode_messages(sys_enc, it, ctx), "temperature": 0.0,
                   "max_tokens": args.max_tokens}
        try:
            data, secs = http_json(base + "/chat/completions", payload, key, args.timeout)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"/chat/completions に失敗しました: {e}")
        rep = show_reply(f"符号化 {it['id']} 「{it['ja']}」 正解 {gold}", data, secs)
        text = strip_reasoning(rep["content"])
        cand = extract_axl(text)
        rep["ok"], rep["cand"], rep["clean"] = cand == gold, cand, bool(cand) and cand == text.strip()
        print(f"整形後: AXL 行={cand!r}  正解と一致={rep['ok']}  AXL 1行のみ={rep['clean']}")
        enc.append(rep)
    it = read_jsonl(args.testset)[0]
    _, gold, _ = item_lines(cond, it)
    d = axl.Document(cond.dict)
    gloss = entities_to_names(axl.decode(d, d.feed(gold), "ja"))
    user = f"登場人物: " + ", ".join(f"{k}={v}" for k, v in ENT_NAME.items()) + f"\nORIGINAL: {it['ja']}\nCANDIDATE: {gloss}"
    payload = {"model": args.judge_model or args.model, "temperature": 0.0, "max_tokens": args.judge_max_tokens,
               "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]}
    data, secs = http_json(base + "/chat/completions", payload, key, args.timeout)
    jr = show_reply("判定員(正しい訳を渡して SCORE: 2 が返るはず)", data, secs)
    jscore = re.search(r"SCORE\s*[:：]\s*([012])", strip_reasoning(jr["content"]))
    print(f"判定員の SCORE: {jscore.group(1) if jscore else '読み取れません'}")

    print("\n=== 診断 ===")
    for name, r in [("符号化", enc[0]), ("符号化", enc[1]), ("判定員", jr)]:
        thinking = any(k.startswith("reasoning") for k in r["extras"]) or any(
            a in r["content"] for a, _ in _THINK_MARKUP)
        if r["finish"] == "length":
            notes.append(f"{name}: 出力が max_tokens で打ち切られています"
                         + ("(思考が長く、答えまで届いていません)" if thinking else "(出力が冗長です)")
                         + f"。{'--judge-max-tokens' if name == '判定員' else '--max-tokens'} を増やすか、思考を切ってください。")
        if thinking:
            notes.append(f"{name}: モデルが思考しています。1 呼び出しが長くなり、全件で数時間かかる場合があります。")
        if not r["content"].strip() and name != "判定員":
            notes.append(f"{name}: content が空です。")
    if not any(r["cand"] for r in enc):
        notes.append("符号化: AXL の行を抽出できません。上の content を確認してください。")
    if enc[0]["cand"] and not all(r["clean"] for r in enc):
        notes.append("符号化: AXL 以外の文字が付いています(抽出はできています)。仕様の指示を守れていない度合いは、レポートの「出力形式」で見えます。")
    if not jscore:
        notes.append("判定員: SCORE を読み取れません。--judge-max-tokens を増やすか、判定用のモデルを変えてください。")
    p = enc[0]["usage"].get("prompt_tokens")
    if p:
        notes.append(f"1 回の入力は約 {p} トークンです。コンテキスト長は「入力+max_tokens」より大きくしてください(目安 {p + args.max_tokens} 以上)。")
    if enc[1]["secs"] < 0.6 * enc[0]["secs"]:
        notes.append(f"2 回目(同じ仕様プロンプト)が速く({enc[0]['secs']:.0f}s → {enc[1]['secs']:.0f}s)、先頭部分のキャッシュが効いているようです。")
    t_enc, t_j = statistics.mean(r["secs"] for r in enc), jr["secs"]
    notes.append(f"見積(1 条件・1 試行): 全タスク {(327 * t_enc + 327 * t_j) / 60:.0f} 分、--tasks encode だけなら {(109 * (t_enc + t_j)) / 60:.0f} 分。")
    for n in notes:
        print("- " + n)
    if not any("打ち切" in n or "空" in n or "抽出できません" in n or "一覧にありません" in n for n in notes):
        print("- 大きな問題は見つかりませんでした。")


# ----------------------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--testset", default=TESTSET)
        p.add_argument("--fewshot", default=FEWSHOT)
        p.add_argument("--conditions", help="JSON list of {name, dict, map}; default: v0.1 only")
        p.add_argument("--shots", type=int, default=10, help="number of few-shot examples (first N of the pool)")

    s = sub.add_parser("spec")
    common(s)
    s.add_argument("--task", choices=["encode", "decode"], default="encode")
    s.add_argument("--tokenizer")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_spec)

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--url", required=True, help="OpenAI-compatible base URL (…/v1), or `mock` / `mock:0.3`")
    r.add_argument("--model", default="local")
    r.add_argument("--api-key")
    r.add_argument("--judge-url")
    r.add_argument("--judge-model")
    r.add_argument("--no-judge", action="store_true")
    r.add_argument("--tasks", default="encode,decode,roundtrip")
    r.add_argument("--runs", type=int, default=1)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-tokens", type=int, default=400)
    r.add_argument("--judge-max-tokens", type=int, default=400,
                   help="token budget of the judge; thinking models need much more (the verdict is 2 short lines)")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--limit", type=int)
    r.add_argument("--categories")
    r.add_argument("--cache", help="JSONL cache of model responses; makes re-runs and resuming free")
    r.add_argument("--seed", type=int, default=0, help="mock only")
    r.add_argument("--out", default="results.jsonl")
    r.set_defaults(fn=cmd_run)

    p = sub.add_parser("report")
    common(p)
    p.add_argument("results", nargs="+")
    p.add_argument("--tokenizer")
    p.add_argument("--threshold", action="append", help="e.g. parse=0.9 (repeatable)")
    p.add_argument("-o", "--output")
    p.set_defaults(fn=cmd_report)

    c = sub.add_parser("check", help="3 cheap calls: raw replies, latency, and a diagnosis of the setup")
    common(c)
    c.add_argument("--url", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--api-key")
    c.add_argument("--judge-model")
    c.add_argument("--max-tokens", type=int, default=400)
    c.add_argument("--judge-max-tokens", type=int, default=400)
    c.add_argument("--timeout", type=int, default=900)
    c.set_defaults(fn=cmd_check)

    j = sub.add_parser("rejudge")
    common(j)
    j.add_argument("results")
    j.add_argument("--url", required=True)
    j.add_argument("--model", required=True)
    j.add_argument("--api-key")
    j.add_argument("--judge-max-tokens", type=int, default=400)
    j.add_argument("--workers", type=int, default=1)
    j.add_argument("--cache")
    j.add_argument("-o", "--out", default="rejudged.jsonl")
    j.set_defaults(fn=cmd_rejudge)

    a = sub.add_parser("audit-export")
    a.add_argument("results")
    a.add_argument("-n", type=int, default=30)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("-o", "--output", default="audit.csv")
    a.set_defaults(fn=cmd_audit_export)

    g = sub.add_parser("audit-agree")
    g.add_argument("csv")
    g.set_defaults(fn=cmd_audit_agree)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
