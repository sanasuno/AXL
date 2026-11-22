#!/usr/bin/env python3
"""Token-cost optimizer for AXL roots.

Re-assigns the free roots of an AXL dictionary so that, under the tokenizer of the model you
actually run, as many roots as possible cost a single token.  Domain letter (1st char) and
part-of-speech range (2nd char: a-h predicate, i-p noun, q-z modifier) are always preserved.

Subcommands
  measure   per-root token cost of a dictionary (and, with --text, the token count of a file)
  optimize  re-assign roots -> new dictionary + migration map + report
  rewrite   migrate AXL text from the old roots to the new ones (parser based, checksums redone)
  freq      count root usage in .axl files, to weight the optimization (--freq)

Tokenizer specs (--tokenizer)
  tiktoken:cl100k_base        OpenAI-style BPE (needs `pip install tiktoken`)
  hf:/path/to/tokenizer.json  Hugging Face tokenizers file, or hf:<hub name>
  sp:/path/to/model.model     SentencePiece (needs `pip install sentencepiece`)
  llamacpp:http://host:8080   llama.cpp server, uses its /tokenize endpoint (your local model)
  char                        1 char = 1 token, dry run only
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import statistics
import sys
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axl  # noqa: E402

LEGACY = ("aba abe cab cad cak dab fab kab kad kae lab lac mab nab nad hac "
          "jin kin kip dim fin gin eqa eqb kqa kqb").split()
POS_RANGE = {"P": "abcdefgh", "N": "ijklmnop", "M": "qrstuvwxyz"}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORDLISTS = ["/usr/share/dict/words", "/usr/share/dict/american-english", "/usr/share/dict/british-english"]

# Where a root really appears in AXL text.  "§" marks the root; its cost is the number of tokens
# the root adds to the carrier (carrier with the root minus carrier without it).
CARRIERS = {
    "P": [".§ U1 kin7", "{§ U1 kin7}"],
    "N": [".kab U1 §7", ".kab U1 §"],
    "M": [".kab U1 kin7:§", "{-§ U1}"],
}


# ----------------------------------------------------------------------------- tokenizer backends
class Backend:
    name = "?"

    def count(self, text: str) -> int:
        raise NotImplementedError

    def count_many(self, texts: list) -> list:
        return [self.count(t) for t in texts]


class CharBackend(Backend):
    name = "char"

    def count(self, text):
        return len(text)


class TiktokenBackend(Backend):
    def __init__(self, enc_name):
        import tiktoken
        self.name = f"tiktoken:{enc_name}"
        self.enc = tiktoken.get_encoding(enc_name)

    def count(self, text):
        return len(self.enc.encode(text, disallowed_special=()))


class HFBackend(Backend):
    def __init__(self, spec):
        from tokenizers import Tokenizer
        self.name = f"hf:{spec}"
        self.tok = Tokenizer.from_file(spec) if os.path.exists(spec) else Tokenizer.from_pretrained(spec)

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def count_many(self, texts):
        return [len(e.ids) for e in self.tok.encode_batch(texts, add_special_tokens=False)]


class SPBackend(Backend):
    def __init__(self, path):
        import sentencepiece as spm
        self.name = f"sp:{path}"
        self.sp = spm.SentencePieceProcessor(model_file=path)

    def count(self, text):
        return len(self.sp.encode(text))


class LlamaCppBackend(Backend):
    def __init__(self, url, workers=8):
        self.name = f"llamacpp:{url}"
        self.url = url.rstrip("/") + "/tokenize"
        self.workers = workers

    def count(self, text):
        req = urllib.request.Request(self.url, data=json.dumps({"content": text, "add_special": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return len(json.load(r)["tokens"])

    def count_many(self, texts):
        with cf.ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self.count, texts))


def make_backend(spec: str, workers: int = 8) -> Backend:
    kind, _, arg = spec.partition(":")
    if kind == "char":
        return CharBackend()
    if kind == "tiktoken":
        return TiktokenBackend(arg)
    if kind == "hf":
        return HFBackend(arg)
    if kind == "sp":
        return SPBackend(arg)
    if kind == "llamacpp":
        return LlamaCppBackend(arg, workers)
    raise SystemExit(f"unknown tokenizer spec: {spec}")


# ----------------------------------------------------------------------------- cost model
def root_costs(backend: Backend, roots_by_pos: dict) -> dict:
    texts = set()
    for pos, roots in roots_by_pos.items():
        for car in CARRIERS[pos]:
            texts.add(car.replace("§", ""))
            texts.update(car.replace("§", r) for r in roots)
    texts = sorted(texts)
    counts = dict(zip(texts, backend.count_many(texts)))
    out = {}
    for pos, roots in roots_by_pos.items():
        for r in roots:
            out[r] = statistics.mean(counts[c.replace("§", r)] - counts[c.replace("§", "")]
                                     for c in CARRIERS[pos])
    return out


def load_dict(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_wordlist(path):
    paths = [path] if path else WORDLISTS
    for p in paths:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                return {w.strip().lower() for w in f if len(w.strip()) == 3 and w.strip().isalpha()}
    return None


def reserved_roots() -> set:
    return set(axl.TYPES) | {u for u in axl.UNITS if len(u) == 3}


# ----------------------------------------------------------------------------- optimization
def pool_for(domain: str, pos: str, mode: str, cls: str) -> list:
    classes = POS_RANGE[pos] if mode == "class" else cls
    return [domain + c + l for c in classes for l in LETTERS]


def optimize(words: list, backend: Backend, mode: str = "class", pinned=LEGACY,
             avoid: Optional[set] = None, weights: Optional[dict] = None):
    """Return (new_words, mapping old->new, cost_before, cost_after)."""
    weights = weights or {}
    pinned = set(pinned)
    reserved = reserved_roots()
    groups = {}
    for i, w in enumerate(words):
        key = (w["domain"], w["pos"]) if mode == "class" else (w["domain"], w["root"][1], w["pos"])
        groups.setdefault(key, []).append((i, w))

    taken = {w["root"] for w in words if w["root"] in pinned}
    pools, need = {}, {"P": set(), "N": set(), "M": set()}
    for key, members in groups.items():
        dom, pos = key[0], key[-1] if mode == "letter" else key[1]
        cls = key[1] if mode == "letter" else None
        pool = [r for r in pool_for(dom, pos, mode, cls)
                if r not in taken and r not in reserved and not (avoid and r in avoid)]
        pools[key] = pool
        need[pos].update(pool)
    for w in words:
        need[w["pos"]].add(w["root"])
    costs = root_costs(backend, need)

    mapping = {}
    for key, members in groups.items():
        free = [(i, w) for i, w in members if w["root"] not in pinned]
        for i, w in members:
            if w["root"] in pinned:
                mapping[w["root"]] = w["root"]
        if not free:
            continue
        current = {w["root"] for _, w in free}
        pool = sorted(pools[key], key=lambda r: (costs[r], r not in current, r))
        if len(pool) < len(free):
            raise SystemExit(f"pool too small for group {key}: {len(pool)} < {len(free)}")
        chosen = pool[: len(free)]
        wts = [weights.get(w["root"], 1.0) for _, w in free]
        if len(set(wts)) == 1:  # uniform weights: keep roots that are still chosen (stability)
            keep = {w["root"]: w["root"] for _, w in free if w["root"] in chosen}
            rest = [r for r in chosen if r not in keep.values()]
            for _, w in free:
                mapping[w["root"]] = keep.get(w["root"]) or rest.pop(0)
        else:
            order = sorted(range(len(free)), key=lambda k: (-wts[k], k))
            for rank, k in enumerate(order):
                mapping[free[k][1]["root"]] = chosen[rank]

    new_words = sorted(({**w, "root": mapping[w["root"]]} for w in words), key=lambda w: w["root"])
    assert len({w["root"] for w in new_words}) == len(words), "root collision"
    before = {w["root"]: costs[w["root"]] for w in words}
    after = {mapping[w["root"]]: costs[mapping[w["root"]]] for w in words}
    return new_words, mapping, before, after


def remap_types(data: dict, mapping: dict) -> dict:
    types = data.get("types")
    slot = types["slot_types"] if types else {k: list(v) for k, v in axl.SLOT_TYPES.items()}
    noun = types["noun_types"] if types else dict(axl.NOUN_TYPES)
    return {"slot_types": {mapping.get(k, k): v for k, v in slot.items()},
            "noun_types": {mapping.get(k, k): v for k, v in noun.items()}}


# ----------------------------------------------------------------------------- report
def make_report(words, mapping, before, after, backend_name, mode, weights):
    pos = {w["root"]: w["pos"] for w in words}

    lines = ["# AXL root optimization report", "",
             f"- tokenizer: `{backend_name}`  /  mode: `{mode}`",
             f"- words: {len(words)}  /  changed: {sum(1 for k, v in mapping.items() if k != v)}", "",
             "| 品詞 | 語数 | 平均コスト(前) | 平均コスト(後) | 1トークン以下(前) | 1トークン以下(後) |",
             "|---|---|---|---|---|---|"]
    names = {"P": "述語", "N": "名詞", "M": "修飾"}
    for p in "PNM":
        olds = [w["root"] for w in words if w["pos"] == p]
        b = [before[o] for o in olds]
        a = [after[mapping[o]] for o in olds]
        lines.append(f"| {names[p]} | {len(olds)} | {statistics.mean(b):.2f} | {statistics.mean(a):.2f} | "
                     f"{sum(x <= 1 for x in b)} | {sum(x <= 1 for x in a)} |")
    allb = [before[w["root"]] for w in words]
    alla = [after[mapping[w["root"]]] for w in words]
    wsum = sum(weights.get(w["root"], 1.0) for w in words)
    wb = sum(weights.get(w["root"], 1.0) * before[w["root"]] for w in words) / wsum
    wa = sum(weights.get(w["root"], 1.0) * after[mapping[w["root"]]] for w in words) / wsum
    lines += ["", f"- 全体の平均: {statistics.mean(allb):.2f} → {statistics.mean(alla):.2f} トークン/語根",
              f"- 重み付き平均: {wb:.2f} → {wa:.2f}", "",
              "## 固定した既存語のコスト(仕様 v0.1 で名前が決まっている語)", "",
              "| 語根 | コスト |", "|---|---|"]
    for r in LEGACY:
        if r in before and mapping.get(r) == r:
            lines.append(f"| `{r}` | {before[r]:.1f} |")
    still = sorted((r for r in after if after[r] > 1 and r not in LEGACY), key=lambda r: -after[r])
    lines += ["", f"## 2トークン以上のまま残った語根: {len(still)} 語", ""]
    if still:
        lines.append("領域・品詞の範囲に 1 トークンの候補が足りなかった語です。" +
                     "`--allow-english` を付けるか、`--mode class` を使うと減ります。")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- rewrite / freq
def iter_terms(terms):
    for t in terms:
        yield t
        if t.kind == "list":
            yield from iter_terms(t.items)
        if t.kind == "embed":
            yield from iter_terms(t.clause.args)


def iter_roots(clause):
    yield clause.root
    for t in iter_terms(clause.args):
        if t.kind == "noun":
            yield t.root
        if t.attr:
            yield t.attr
        if t.kind == "embed":
            yield t.clause.root


def remap_clause(clause, mapping):
    clause.root = mapping.get(clause.root, clause.root)
    for t in iter_terms(clause.args):
        if t.kind == "noun":
            t.root = mapping.get(t.root, t.root)
        if t.attr:
            t.attr = mapping.get(t.attr, t.attr)
        if t.kind == "embed":
            t.clause.root = mapping.get(t.clause.root, t.clause.root)


def rewrite_lines(lines, old_dict: axl.Dictionary, new_hash: str, mapping: dict) -> list:
    doc = axl.Document(old_dict)
    out = []
    for n, line in enumerate(lines, 1):
        text = line.rstrip("\n")
        stripped = text.strip()
        if not stripped:
            out.append(text)
            continue
        had_chk = re.search(r"\|([0-9a-z]{2})$", stripped) is not None
        try:
            r = doc.feed(stripped)
        except axl.AXLError as e:
            raise SystemExit(f"line {n}: {e}: {text}")
        if isinstance(r, axl.Clause):
            remap_clause(r, mapping)
            body = r.fmt()
        elif isinstance(r, axl.Response):
            body = "=" + r.value
        else:  # meta line
            body = re.sub(r"\|[0-9a-z]{2}$", "", stripped)
            if r.kind == "axl":
                body = re.sub(r"d=[0-9a-f]+", f"d={new_hash}", body)
        out.append(axl.with_checksum(body) if had_chk else body)
    return out


# ----------------------------------------------------------------------------- CLI
def cmd_measure(a):
    data = load_dict(a.dict)
    backend = make_backend(a.tokenizer, a.workers)
    pos_roots = {p: [w["root"] for w in data["words"] if w["pos"] == p] for p in "PNM"}
    costs = root_costs(backend, pos_roots)
    hist = Counter(round(c) for c in costs.values())
    print(f"tokenizer {backend.name}  words {len(costs)}  mean {statistics.mean(costs.values()):.2f}")
    print("cost histogram:", dict(sorted(hist.items())))
    if a.text:
        txt = read_text(a.text)
        print(f"{a.text}: {backend.count(txt)} tokens")
    if a.verbose:
        for r, c in sorted(costs.items(), key=lambda kv: -kv[1])[:20]:
            print(f"  {r}  {c:.1f}")


def cmd_optimize(a):
    data = load_dict(a.dict)
    backend = make_backend(a.tokenizer, a.workers)
    avoid = None
    if not a.allow_english:
        avoid = load_wordlist(a.wordlist)
        if avoid is None:
            print("warning: no word list found (pass --wordlist); English words are NOT avoided", file=sys.stderr)
    weights = load_dict(a.freq) if a.freq else {}
    pinned = [] if a.release_legacy else LEGACY
    new_words, mapping, before, after = optimize(data["words"], backend, a.mode, pinned, avoid, weights)

    os.makedirs(a.out_dir, exist_ok=True)
    meta = dict(data["meta"])
    old_hash = axl.hash_words(data["words"])
    new_hash = axl.hash_words(new_words)
    meta.update({"dict_version": data["meta"].get("dict_version", "0.1") + "-opt", "dict_hash": new_hash,
                 "optimization": {"tokenizer": backend.name, "mode": a.mode, "source_hash": old_hash,
                                  "pinned": list(pinned), "avoid_english": avoid is not None}})
    old_canon = data.get("canon", {})
    canon = {mapping[o]: old_canon.get(o, o) for o in mapping if old_canon.get(o, o) != mapping[o]}
    out = {"meta": meta, "types": remap_types(data, mapping), "canon": canon, "words": new_words}
    dpath = os.path.join(a.out_dir, f"axl_dict_{new_hash}.json")
    write_json(dpath, out)
    mpath = os.path.join(a.out_dir, f"migration_{old_hash}_to_{new_hash}.json")
    write_json(mpath, {"from": old_hash, "to": new_hash, "map": {k: v for k, v in mapping.items() if k != v}})
    gl = {w["root"]: w["gloss_ja"] for w in data["words"]}
    with open(os.path.join(a.out_dir, "mapping.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["old", "new", "gloss_ja", "cost_before", "cost_after"])
        for old, new in sorted(mapping.items()):
            wr.writerow([old, new, gl[old], f"{before[old]:.1f}", f"{after[new]:.1f}"])
    report = make_report(data["words"], mapping, before, after, backend.name, a.mode, weights)
    write_text(os.path.join(a.out_dir, "report.md"), report)
    print(report)
    print(f"wrote {dpath}\n      {mpath}\n      {a.out_dir}/mapping.csv  {a.out_dir}/report.md")
    # sanity: the new dictionary must load and verify its own hash
    axl.Dictionary.load(dpath)


def cmd_rewrite(a):
    old = axl.Dictionary.load(a.old)
    new = axl.Dictionary.load(a.new)
    mp = load_dict(a.map)
    if mp["from"] != old.hash or mp["to"] != new.hash:
        raise SystemExit(f"map is {mp['from']}->{mp['to']}, dictionaries are {old.hash}->{new.hash}")
    lines = read_text(a.input).splitlines()
    out = rewrite_lines(lines, old, new.hash, mp["map"])
    text = "\n".join(out) + "\n"
    if a.output:
        write_text(a.output, text)
    else:
        sys.stdout.write(text)


def cmd_freq(a):
    d = axl.Dictionary.load(a.dict)
    cnt = Counter()
    for path in a.files:
        doc = axl.Document(d)
        for line in read_text(path).splitlines():
            try:
                r = doc.feed(line)
            except axl.AXLError:
                continue
            if isinstance(r, axl.Clause):
                cnt.update(iter_roots(r))
    write_json(a.output, dict(cnt.most_common()))
    print(f"{sum(cnt.values())} root occurrences, {len(cnt)} distinct -> {a.output}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_dict = axl.DEFAULT_DICT

    m = sub.add_parser("measure")
    m.add_argument("--dict", default=default_dict)
    m.add_argument("--tokenizer", required=True)
    m.add_argument("--text")
    m.add_argument("--verbose", action="store_true")
    m.add_argument("--workers", type=int, default=8)
    m.set_defaults(fn=cmd_measure)

    o = sub.add_parser("optimize")
    o.add_argument("--dict", default=default_dict)
    o.add_argument("--tokenizer", required=True)
    o.add_argument("--mode", choices=["class", "letter"], default="class",
                   help="class: any class letter inside the POS range (more freedom); "
                        "letter: only the 3rd letter changes (sub-groups kept)")
    o.add_argument("--release-legacy", action="store_true",
                   help="also re-assign the 26 roots named in spec v0.1 (breaks old text; use rewrite)")
    o.add_argument("--allow-english", action="store_true",
                   help="allow roots that are real English words (cheaper, but they can mislead the model)")
    o.add_argument("--wordlist", help="word list used to avoid English words (default: system dictionary)")
    o.add_argument("--freq", help="JSON root->weight from the `freq` subcommand")
    o.add_argument("--out-dir", default="optimized")
    o.add_argument("--workers", type=int, default=8)
    o.set_defaults(fn=cmd_optimize)

    r = sub.add_parser("rewrite")
    r.add_argument("input")
    r.add_argument("--old", default=default_dict)
    r.add_argument("--new", required=True)
    r.add_argument("--map", required=True)
    r.add_argument("-o", "--output")
    r.set_defaults(fn=cmd_rewrite)

    f = sub.add_parser("freq")
    f.add_argument("files", nargs="+")
    f.add_argument("--dict", default=default_dict)
    f.add_argument("-o", "--output", default="freq.json")
    f.set_defaults(fn=cmd_freq)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
