#!/usr/bin/env python3
"""AXL (ASCII Compact Language) reference implementation.

Usage:  python axl.py parse 'LINE' | file FILE | hash | demo
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field, replace
from typing import Optional

DEFAULT_DICT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "axl_dict.json")


class AXLError(Exception):
    """Error with an AXL error code: syn, dict, chk, unk, ref, type, dup."""

    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"#err {code} {detail}".strip())


# ----------------------------------------------------------------------------- dictionary
def hash_words(words: list) -> str:
    canon = json.dumps(sorted(words, key=lambda e: e["root"]), ensure_ascii=False,
                       sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:4]


class Dictionary:
    def __init__(self, words: list, types: Optional[dict] = None):
        self.words = {w["root"]: dict(w) for w in words}
        self.hash = hash_words(words)  # hash of the loaded file only, not runtime #d additions
        # type tables follow the roots: a dictionary with re-assigned roots carries its own tables
        types = types or {}
        self.slot_types = ({k: tuple(v) for k, v in types["slot_types"].items()}
                           if "slot_types" in types else SLOT_TYPES)
        self.noun_types = types["noun_types"] if "noun_types" in types else NOUN_TYPES
        self.meta: dict = {}
        self.canon_map: dict = {}  # re-assigned root -> its v0.1 root (built-in semantics follow v0.1 names)

    def canon(self, root: str) -> str:
        return self.canon_map.get(root, root)

    @classmethod
    def load(cls, path: str = DEFAULT_DICT) -> "Dictionary":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        d = cls(data["words"], data.get("types"))
        d.meta = data.get("meta", {})
        d.canon_map = data.get("canon", {})
        declared = data.get("meta", {}).get("dict_hash")
        if declared and declared != d.hash:
            raise AXLError("dict", f"file declares {declared}, computed {d.hash}")
        return d

    def get(self, root: str) -> dict:
        w = self.words.get(root)
        if w is None:
            raise AXLError("unk", root)
        return w

    def define(self, root: str, arity: int, gloss: str) -> None:
        if not re.fullmatch(r"[a-z]{3}", root):
            raise AXLError("syn", f"bad root {root}")
        if root in self.words:
            raise AXLError("dup", root)
        c = root[1]
        if "a" <= c <= "h":
            pos = "P"
            if not 1 <= arity <= 3:
                raise AXLError("syn", f"predicate arity must be 1-3: {root}/{arity}")
        elif "i" <= c <= "p":
            pos, arity = "N", 0
        else:
            pos, arity = "M", 1
        self.words[root] = {"root": root, "pos": pos, "domain": root[0], "arity": arity,
                            "gloss_ja": gloss, "gloss_en": gloss}


# ----------------------------------------------------------------------------- units
def _u(factor, **dims):
    return (factor, tuple(sorted(dims.items())))


UNITS = {
    "s": _u(1, time=1), "ms": _u(1e-3, time=1), "us": _u(1e-6, time=1),
    "min": _u(60, time=1), "h": _u(3600, time=1), "d": _u(86400, time=1), "wk": _u(604800, time=1),
    "m": _u(1, length=1), "cm": _u(1e-2, length=1), "mm": _u(1e-3, length=1), "km": _u(1e3, length=1),
    "kg": _u(1, mass=1), "g": _u(1e-3, mass=1), "mg": _u(1e-6, mass=1),
    "by": _u(1, data=1), "kby": _u(1e3, data=1), "mby": _u(1e6, data=1),
    "gby": _u(1e9, data=1), "tby": _u(1e12, data=1), "bit": _u(0.125, data=1),
    "hz": _u(1, time=-1), "khz": _u(1e3, time=-1), "mhz": _u(1e6, time=-1), "ghz": _u(1e9, time=-1),
    "pct": _u(0.01),
    "jpy": _u(1, jpy=1), "usd": _u(1, usd=1), "eur": _u(1, eur=1),
}


def _dnorm(d: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in d.items() if v))


def dmul(a: tuple, b: tuple, sign: int = 1) -> tuple:
    r = dict(a)
    for k, v in b:
        r[k] = r.get(k, 0) + sign * v
    return _dnorm(r)


def dstr(d: tuple) -> str:
    return "*".join(f"{k}^{v}" for k, v in d) or "1"


@dataclass(frozen=True)
class Quant:
    lo: float
    hi: float
    dims: tuple = ()

    def _same(self, o: "Quant", op: str):
        if self.dims != o.dims:
            raise AXLError("type", f"{op}: dimension {dstr(self.dims)} vs {dstr(o.dims)}")

    def add(self, o):
        self._same(o, "add")
        return Quant(self.lo + o.lo, self.hi + o.hi, self.dims)

    def sub(self, o):
        self._same(o, "sub")
        return Quant(self.lo - o.hi, self.hi - o.lo, self.dims)

    def mul(self, o):
        ps = [a * b for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return Quant(min(ps), max(ps), dmul(self.dims, o.dims))

    def div(self, o):
        if o.lo <= 0 <= o.hi:
            return None
        ps = [a / b for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return Quant(min(ps), max(ps), dmul(self.dims, o.dims, -1))


def tri_gt(a, b):
    """True/False/None: is a definitely greater than b?"""
    if a.lo > b.hi:
        return True
    if a.hi <= b.lo:
        return False
    return None


def tri_eq(a, b):
    ta, tb = (a.lo, a.hi), (b.lo, b.hi)
    if a.lo == a.hi and b.lo == b.hi:
        return math.isclose(a.lo, b.lo, rel_tol=1e-9, abs_tol=1e-12)
    if all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(ta, tb)):
        return True
    if a.hi < b.lo or b.hi < a.lo:
        return False
    return None


# ----------------------------------------------------------------------------- types
TYPES = {"ent", "agt", "dat", "plc", "tim", "num", "qty", "prp"}
PARENT = {"agt": "ent", "dat": "ent", "plc": "ent", "tim": "ent", "num": "ent", "prp": "ent", "qty": "num"}

NOUN_TYPES = {
    "jin": "agt", "jig": "agt", "jia": "agt", "jib": "agt",
    "kin": "dat", "kip": "dat", "dim": "dat", "kif": "dat", "kih": "dat", "kii": "dat",
    "fin": "plc", "fid": "plc", "gin": "tim", "gib": "tim", "gic": "tim", "gid": "tim",
    "hia": "num", "hib": "num", "hic": "num", "hid": "num", "hie": "num", "hif": "num",
    "lia": "prp", "lic": "prp", "lid": "prp", "lie": "prp",
}

A, D, P, PL, N, E = "agt", "dat", "prp", "plc", "num", "ent"
SLOT_TYPES = {
    "cab": (A, E), "cad": (A, E), "cak": (A, E, E),
    "dab": (A, A, "prp|dat"), "daa": (A, A, "prp|dat"), "dac": (A, A, "prp|dat"),
    "dad": (A, A, "prp|dat"), "dae": (A, A, "prp|dat"), "daf": (A, A, "prp|dat"), "dai": (A, A, "prp|dat"),
    "kab": (A, E), "kad": (A, D, PL), "kae": (A, D, PL), "kaa": (A, D, "agt|plc"),
    "kac": (A, D), "kaf": (A, D, "dat|plc"), "kag": (A, D, D),
    "kah": (A, D), "kai": (A, D), "kaj": (A, D), "kak": (A, D), "kal": (A, D), "kam": (A, D),
    "faa": (E, PL), "fab": (A, E, PL), "fac": (E, PL), "fad": (E, PL), "fag": (E, PL),
    "hab": (N, N, N), "had": (N, N, N), "hae": (N, N, N), "haf": (N, N, N),
    "hac": (E, E), "haa": (E, E),  # comparison is open: sizes of data, times, quantities (spec example)
    "lac": (P, P), "laa": (P, P), "lad": (P, P), "lae": (P, P), "laf": (P, P),
    "mab": (P, P), "maa": (P, P), "mac": (P, P), "maf": (P, P),
    "nab": (A, E), "nad": (A, E), "naa": (A, E), "nac": (A, E), "nae": (A, E),
    "naf": (A, E), "nag": (A, E, E), "nai": (A, E, A), "nah": (A, E), "naj": (A, E),
    "nak": (A, E), "nal": (A, E),
    "jac": (A, E), "jaf": (A, A), "jad": (A, A, "prp|ent"), "jae": (A, A, "prp|ent"), "jag": (A, A, "prp|ent"),
    "paa": (A, E, A), "pab": (A, E, A), "pac": (A, "num|ent", A),
}

OPAQUE_DOMAINS = {"c", "d"}  # cognition / communication: embedded content is not asserted


def is_subtype(actual: str, expected: str) -> bool:
    exp = expected.split("|")
    t = actual
    while t:
        if t in exp:
            return True
        t = PARENT.get(t)
    return "ent" in exp


# ----------------------------------------------------------------------------- AST
@dataclass
class Term:
    kind: str  # empty noun ent var ref num qty time embed list
    raw: str = ""
    root: Optional[str] = None
    idx: Optional[str] = None
    attr: Optional[str] = None
    ty: Optional[str] = None
    clause: Optional["Clause"] = None
    items: list = field(default_factory=list)
    lo: Optional[str] = None
    hi: Optional[str] = None
    unit: Optional[str] = None
    interval: bool = False

    def fmt(self) -> str:
        if self.kind == "embed":
            s = "{" + self.clause.fmt() + "}"
        elif self.kind == "list":
            s = "[" + " ".join(t.fmt() for t in self.items) + "]"
        elif self.kind == "noun":
            s = self.root + (self.idx or "")
        else:
            s = self.raw or "_"
        if self.attr:
            s += ":" + self.attr
        if self.ty:
            s += "::" + self.ty
        return s


@dataclass
class Clause:
    root: str
    args: list
    act: Optional[str] = None
    neg: Optional[int] = None  # None = no negation, 0 = whole clause, k = slot k
    tense: Optional[str] = None
    conf: Optional[int] = None

    def fmt(self) -> str:
        args = list(self.args)
        while args and args[-1].kind == "empty":
            args.pop()
        neg = "" if self.neg is None else ("-" if self.neg == 0 else f"-{self.neg}")
        s = (self.act or "") + neg + self.root + (self.tense or "")
        if args:
            s += " " + " ".join(a.fmt() for a in args)
        if self.conf is not None:
            s += f" @{self.conf}"
        return s


@dataclass
class Response:
    value: str  # y n u


@dataclass
class Meta:
    kind: str
    data: dict


# ----------------------------------------------------------------------------- checksum
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def checksum(body: str) -> str:
    v = sum(ord(c) for c in body) % 1296
    return B36[v // 36] + B36[v % 36]


def with_checksum(body: str) -> str:
    return f"{body}|{checksum(body)}"


# ----------------------------------------------------------------------------- parser
PRED_RE = re.compile(r"^(?P<neg>-(?P<scope>[1-3])?)?(?P<root>[a-z]{3})(?P<tense>[<>*^])?$")
TOKEN_RE = re.compile(r"\{|\}|\[|\]|[^\s{}\[\]]+")
ATOM_RE = re.compile(r"^(?P<base>[^:]+)(?::(?P<attr>[a-z]{3}))?(?:::(?P<ty>[a-z]{3}))?$")
NUM = r"-?\d+(?:\.\d+)?"
QRE = re.compile(rf"^(?:(?P<lo>{NUM})(?P<dots>\.\.)?(?P<hi>{NUM})?|(?P<dots2>\.\.)(?P<hi2>{NUM}))(?:'(?P<unit>[a-z]+))?$")
TIME = r"&\d{4}-\d{2}-\d{2}(?:T\d{2}(?:\.\d{2}(?:\.\d{2})?)?)?"
TRE = re.compile(rf"^(?P<lo>{TIME})?(?P<dots>\.\.)?(?P<hi>{TIME})?$")


class Parser:
    def __init__(self, dictionary: Dictionary, text: str):
        self.d = dictionary
        self.toks = [(m.group(), m.start() + 1) for m in TOKEN_RE.finditer(text)]
        self.i = 0

    def peek(self):
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def next(self):
        if self.i >= len(self.toks):
            raise AXLError("syn", str((self.toks[-1][1] + len(self.toks[-1][0])) if self.toks else 1))
        t = self.toks[self.i]
        self.i += 1
        return t

    def err(self, pos=None):
        if pos is None:
            pos = self.toks[self.i][1] if self.i < len(self.toks) else (
                self.toks[-1][1] if self.toks else 1)
        raise AXLError("syn", str(pos))

    def clause(self, predtok: str, pos: int, act=None) -> Clause:
        m = PRED_RE.match(predtok)
        if not m:
            self.err(pos)
        w = self.d.get(m.group("root"))
        if w["pos"] == "N":  # modifiers (q-z) act as 1-ary predicates: `-kqa kin7`, `eqb U1`
            raise AXLError("syn", f"{m.group('root')} is a noun, not a predicate (col {pos})")
        arity = w["arity"]
        neg = None
        if m.group("neg"):
            neg = int(m.group("scope")) if m.group("scope") else 0
            if neg > arity:
                raise AXLError("syn", f"negation scope -{neg} exceeds arity of {w['root']} (col {pos})")
        args = []
        for _ in range(arity):
            p = self.peek()
            if p is None or p == "}" or re.fullmatch(r"@\d", p):
                break
            args.append(self.term())
        while len(args) < arity:
            args.append(Term("empty", "_"))
        conf = None
        p = self.peek()
        if p is not None and re.fullmatch(r"@\d", p):
            conf = int(p[1])
            self.i += 1
        return Clause(w["root"], args, act, neg, m.group("tense"), conf)

    def term(self) -> Term:
        tok, pos = self.next()
        if tok == "{":
            ptok, ppos = self.next()
            if ptok in ("}", "{", "[", "]"):
                self.err(ppos)
            c = self.clause(ptok, ppos)
            close, cpos = self.next()
            if close != "}":
                self.err(cpos)
            return Term("embed", clause=c)
        if tok == "[":
            t = Term("list")
            while True:
                if self.peek() is None:
                    self.err()
                if self.peek() == "]":
                    self.i += 1
                    return t
                t.items.append(self.term())
        if tok in ("}", "]") or tok.startswith("@"):
            self.err(pos)
        return self.atom(tok, pos)

    def atom(self, tok: str, pos: int) -> Term:
        m = ATOM_RE.match(tok)
        if not m:
            self.err(pos)
        base, attr, ty = m.group("base"), m.group("attr"), m.group("ty")
        if attr and self.d.get(attr)["pos"] != "M":
            raise AXLError("syn", f"{attr} is not a modifier (col {pos})")
        if ty and ty not in TYPES:
            raise AXLError("syn", f"unknown type {ty} (col {pos})")
        t = self._base(base, pos)
        t.attr, t.ty = attr, ty
        return t

    def _base(self, base: str, pos: int) -> Term:
        if base == "_":
            return Term("empty", "_")
        if re.fullmatch(r"\$[a-z]", base):
            return Term("var", base)
        if re.fullmatch(r"%\d", base):
            return Term("ref", base, idx=base[1])
        if re.fullmatch(r"[A-Z][A-Za-z0-9]*", base):
            return Term("ent", base)
        if base.startswith("&") or (base.startswith("..") and "&" in base):
            m = TRE.match(base)
            if not m or not (m.group("lo") or m.group("hi")) or (m.group("hi") and not m.group("dots")):
                self.err(pos)
            return Term("time", base, lo=m.group("lo"), hi=m.group("hi"), interval=bool(m.group("dots")))
        m = re.fullmatch(r"([a-z]{3})(\d+)?", base)
        if m:
            w = self.d.get(m.group(1))
            if w["pos"] == "M":  # a predicate root as a term = the action itself (nominalization)
                raise AXLError("syn", f"{m.group(1)} is a modifier, use ':' (col {pos})")
            return Term("noun", base, root=m.group(1), idx=m.group(2))
        m = QRE.match(base)
        if m:
            lo = m.group("lo")
            hi = m.group("hi") or m.group("hi2")
            dots = bool(m.group("dots") or m.group("dots2"))
            if hi and not dots:
                self.err(pos)
            unit = m.group("unit")
            if unit and unit not in UNITS:
                raise AXLError("unk", unit)
            return Term("qty" if unit else "num", base, lo=lo, hi=hi, unit=unit, interval=dots)
        self.err(pos)


# ----------------------------------------------------------------------------- document
def walk_terms(terms):
    for t in terms:
        yield t
        if t.kind == "list":
            yield from walk_terms(t.items)


class Document:
    def __init__(self, dictionary: Optional[Dictionary] = None, strict_checksum: bool = False):
        self.d = dictionary or Dictionary.load()
        self.strict_checksum = strict_checksum
        self.sentences: list = []   # Clause objects, in order
        self.eff: list = []         # effective confidence per sentence
        self.ent_types: dict = {}   # "U1" / "$a" -> type

    # -- parsing
    def feed(self, line: str):
        line = line.rstrip("\n").strip()
        if not line:
            return None
        chk = None
        m = re.search(r"\|([0-9a-z]{2})$", line)
        if m:
            chk, line = m.group(1), line[: m.start()]
            if checksum(line) != chk:
                raise AXLError("chk", f"expected {checksum(line)} got {chk}")
        elif self.strict_checksum and not line.startswith("#"):
            raise AXLError("chk", "missing checksum")
        if line.startswith("#"):
            return self._meta(line)
        act = line[0]
        if act not in ".?!=~":
            raise AXLError("syn", "1")
        rest = line[1:]
        if act == "=" and rest in ("y", "n", "u"):
            return Response(rest)
        p = Parser(self.d, rest)
        if not p.toks:
            raise AXLError("syn", "2")
        ptok, ppos = p.next()
        c = p.clause(ptok, ppos + 1, act)
        if p.peek() is not None:
            p.err()
        self._resolve_refs(c)
        self.sentences.append(c)
        self.eff.append(self.effective_conf(c))
        return c

    def feed_text(self, text: str) -> list:
        return [r for r in (self.feed(l) for l in text.splitlines()) if r is not None]

    def _meta(self, line: str):
        m = re.fullmatch(r"#axl\s+(\d+)(?:\s+d=([0-9a-f]+))?", line)
        if m:
            if m.group(2) and m.group(2) != self.d.hash:
                raise AXLError("dict", f"peer {m.group(2)} local {self.d.hash}")
            return Meta("axl", {"version": int(m.group(1)), "hash": m.group(2)})
        m = re.fullmatch(r'#d\s+([a-z]{3})/(\d)\s+"(.*)"', line)
        if m:
            self.d.define(m.group(1), int(m.group(2)), m.group(3))
            return Meta("define", {"root": m.group(1)})
        m = re.fullmatch(r"#t\s+(\$[a-z]|[A-Z][A-Za-z0-9]*)\s+([a-z]{3})", line)
        if m:
            if m.group(2) not in TYPES:
                raise AXLError("syn", f"unknown type {m.group(2)}")
            self.ent_types[m.group(1)] = m.group(2)
            return Meta("type", {"name": m.group(1), "type": m.group(2)})
        m = re.fullmatch(r"#err\s+(\w+)(?:\s+(.*))?", line)
        if m:
            return Meta("err", {"code": m.group(1), "detail": m.group(2)})
        raise AXLError("syn", "1")

    def _refs(self, clause):
        for t in walk_terms(clause.args):
            if t.kind == "ref":
                yield t
            elif t.kind == "embed":
                yield from self._refs(t.clause)

    def _resolve_refs(self, clause):
        for t in self._refs(clause):
            n = int(t.idx)
            if n < 1 or n > len(self.sentences):
                raise AXLError("ref", t.raw)

    # -- extension 1: confidence composition (min rule; opaque predicates do not propagate)
    def effective_conf(self, clause: Clause) -> int:
        c = 9 if clause.conf is None else clause.conf
        if self.d.get(clause.root)["domain"] in OPAQUE_DOMAINS:
            return c
        for t in walk_terms(clause.args):
            if t.kind == "embed":
                c = min(c, self.effective_conf(t.clause))
            elif t.kind == "ref":
                c = min(c, self.eff[-int(t.idx)])
        return c

    # -- extension 3: type checking
    def term_type(self, t: Term) -> Optional[str]:
        if t.kind == "noun":
            return self.d.noun_types.get(t.root)
        if t.kind == "ent":
            return self.ent_types.get(t.raw)
        if t.kind == "var":
            return self.ent_types.get(t.raw)
        return {"num": "num", "qty": "qty", "time": "tim", "embed": "prp", "ref": "prp"}.get(t.kind)

    def type_issues(self, clause: Clause) -> list:
        issues = []
        slots = self.d.slot_types.get(clause.root)
        for k, t in enumerate(clause.args, 1):
            for x in ([t] if t.kind != "list" else list(walk_terms([t]))[1:]):
                actual = self.term_type(x)
                if x.ty and actual and not is_subtype(actual, x.ty):
                    issues.append(f"slot {k}: {x.fmt()} is {actual}, annotated {x.ty}")
                declared = x.ty or actual
                if slots and declared and not is_subtype(declared, slots[k - 1]):
                    issues.append(f"slot {k}: {x.fmt()} is {declared}, {clause.root} needs {slots[k - 1]}")
            if t.kind == "embed":
                issues += self.type_issues(t.clause)
        return issues

    # -- extension 4: evaluation of numeric / time clauses
    def _quant(self, t: Term) -> Optional[Quant]:
        if t.kind not in ("num", "qty"):
            return None
        f, dims = UNITS[t.unit] if t.unit else (1, ())
        lo = float(t.lo) * f if t.lo is not None else -math.inf
        hi = float(t.hi) * f if t.hi is not None else math.inf
        if not t.interval:
            hi = lo
        return Quant(lo, hi, dims)

    @staticmethod
    def _time(t: Term) -> Optional[Quant]:
        if t.kind != "time":
            return None

        def parse(s):
            if s is None:
                return None
            s = s[1:]
            date, _, tm = s.partition("T")
            y, mo, d = map(int, date.split("-"))
            hh = mm = ss = 0
            if tm:
                parts = [int(x) for x in tm.split(".")]
                hh, mm, ss = (parts + [0, 0])[:3]
            return dt.datetime(y, mo, d, hh, mm, ss, tzinfo=dt.timezone.utc).timestamp()

        lo, hi = parse(t.lo), parse(t.hi)
        lo = -math.inf if (t.interval and lo is None) else lo
        hi = math.inf if (t.interval and hi is None) else hi
        if not t.interval:
            hi = lo
        return Quant(lo, hi, (("timepoint", 1),))

    def evaluate(self, clause: Clause) -> Optional[bool]:
        r = self._eval(clause)
        if clause.neg == 0 and r is not None:
            return not r
        if clause.neg:
            return None
        return r

    def _eval(self, c: Clause):
        c = replace(c, root=self.d.canon(c.root))  # evaluation rules are keyed by the v0.1 root names
        vals = [self._quant(t) or self._time(t) for t in c.args]
        if c.root in ("hab", "had", "hae", "haf"):
            a, b, cc = vals
            if None in (a, b, cc):
                return None
            res = {"hab": b.add, "had": b.sub, "hae": b.mul, "haf": b.div}[c.root](cc)
            if res is None:
                return None
            if res.dims != a.dims:
                raise AXLError("type", f"{c.root}: result {dstr(res.dims)} vs {dstr(a.dims)}")
            return tri_eq(a, res)
        if c.root in ("hac", "haa", "lab", "gab", "gac"):
            a, b = vals[:2]
            if a is None or b is None:
                return None
            if a.dims != b.dims:
                raise AXLError("type", f"{c.root}: {dstr(a.dims)} vs {dstr(b.dims)}")
            if c.root == "lab":
                return tri_eq(a, b)
            if c.root in ("hac", "gac"):  # A > B ; A follows B
                return tri_gt(a, b)
            return tri_gt(b, a)  # haa: A < B ; gab: A precedes B
        return None


# ----------------------------------------------------------------------------- decoder
ACT = {"ja": {".": "断言", "?": "質問", "!": "命令", "=": "応答", "~": "仮定"},
       "en": {".": "assert", "?": "ask", "!": "command", "=": "reply", "~": "hypothesis"}}
TENSE = {"ja": {"<": "過去", ">": "未来", "*": "進行中", "^": "完了"},
         "en": {"<": "past", ">": "future", "*": "ongoing", "^": "perfect"}}


def _num(s):
    return s if s is not None else ""


def render_term(t: Term, d: Dictionary, lang: str = "ja") -> str:
    g = "gloss_" + lang
    if t.kind == "empty":
        s = "(未指定)" if lang == "ja" else "(unspecified)"
    elif t.kind == "noun":
        w = d.words[t.root]
        if w["pos"] == "P":
            s = "〔" + re.sub(r"\b[ABC]\b" if lang == "en" else r"[ABC]", "…", w[g]) + "〕"
        else:
            s = w[g] + (t.idx or "")
    elif t.kind in ("ent", "var"):
        s = t.raw
    elif t.kind == "ref":
        s = f"[{t.idx}文前]" if lang == "ja" else f"[{t.idx} back]"
    elif t.kind in ("num", "qty"):
        u = f" {t.unit}" if t.unit else ""
        if t.interval:
            s = f"{_num(t.lo)}〜{_num(t.hi)}{u}" if lang == "ja" else f"{_num(t.lo)}..{_num(t.hi)}{u}"
        else:
            s = f"{t.lo}{u}"
    elif t.kind == "time":
        s = t.raw.replace("&", "").replace(".", ":", 1) if not t.interval else t.raw.replace("&", "")
    elif t.kind == "embed":
        s = "「" + decode_clause(t.clause, d, lang, None, top=False) + "」"
    else:
        s = "[" + ", ".join(render_term(x, d, lang) for x in t.items) + "]"
    if t.attr:
        s = f"{s}({d.words[t.attr][g]})"
    return s

def ja_predicate(g: str) -> str:
    """修飾語の gloss(連体形)を述語の形にする: 健康な→健康だ、疲れた→疲れている、冷たい→冷たい"""
    if g.endswith(("いる", "ある", "できる", "い")):
        return g
    if g.endswith("た"):
        return g[:-1] + "ている"
    if g.endswith(("な", "の")):
        return g[:-1] + "だ"
    return g + "だ"


def ja_negate(p: str) -> str:
    if p.endswith("ている"):
        return p[:-3] + "ていない"
    if p.endswith("できる"):
        return p[:-3] + "できない"
    if p.endswith("ある"):
        return p[:-2] + "ない"
    if p.endswith("い"):
        return p[:-1] + "くない"
    if p.endswith("だ"):
        return p[:-1] + "ではない"
    return p + "ではない"


_ICHIDAN_PREV = set("えけせてねへめれげぜでべぺいきしちにひみりぎじぢびぴ") | set("見出")
_GODAN_TE = {"う": "って", "つ": "って", "る": "って", "む": "んで", "ぬ": "んで", "ぶ": "んで",
             "く": "いて", "ぐ": "いで", "す": "して"}


def _ja_te(p: str) -> Optional[str]:
    """辞書形の動詞 -> て形(語幹+て/で)。動詞でなければ None。"""
    if p.endswith("する"):
        return p[:-2] + "して"
    if p.endswith("来る"):
        return p[:-2] + "来て"
    if p.endswith("る") and len(p) > 1 and p[-2] in _ICHIDAN_PREV:
        return p[:-1] + "て"
    if p and p[-1] in _GODAN_TE and (p[-1] != "い"):
        return p[:-1] + _GODAN_TE[p[-1]]
    return None


def _ja_ta(te: str) -> str:
    return te[:-1] + ("だ" if te.endswith("で") else "た")


def ja_inflect(p: str, tense: str) -> Optional[str]:
    """文末の述語 p(辞書形・否定形・形容詞)に時制を付ける。付けられなければ None(呼び出し側が注記にする)。
    < 過去 -> 〜た / * 進行中 -> 〜ている / ^ 完了 -> 〜てしまった / > 未来 -> 〜だろう"""
    if tense == ">":
        return p + "だろう"
    if p.endswith("ない"):                              # 否定形: 過去のみ
        return p[:-2] + "なかった" if tense == "<" else None
    if p.endswith("ている"):                            # 知っている, 疲れている
        return {"<": p[:-2] + "いた", "*": p, "^": p[:-2] + "しまった"}.get(tense)
    if p.endswith("である") or p.endswith("ある"):
        if tense == "<":
            return p[:-2] + "あった"
        return None
    if p.endswith("だ"):
        return p[:-1] + "だった" if tense == "<" else None
    if p.endswith("い") and not p.endswith(("たい",)) and p[-2:-1] not in ("え", "け", "せ", "て", "ね", "れ", "べ", "め"):
        return p[:-1] + "かった" if tense == "<" else None   # 形容詞(小さい 等)
    te = _ja_te(p)
    if te is None:
        return None
    if tense == "<":
        return _ja_ta(te)
    if tense == "*":
        return te + "いる"
    if tense == "^":
        return te + "しまった"
    return None


def _ja_split_predicate(tpl: str):
    """テンプレート末尾の述語部分(最後の助詞のあと)を (前, 述語) に分ける。"""
    m = re.search(r"[^ABCはがをにへとでのよりから]+$", tpl)
    return (tpl[:m.start()], m.group()) if m else (tpl, "")


def decode_clause(c: Clause, d: Dictionary, lang: str = "ja", eff: Optional[int] = None, top=True) -> str:
    w = d.words[c.root]
    args = [render_term(a, d, lang) for a in c.args]
    if top and c.act == "?" and lang == "ja":          # 疑問詞の位置は「未指定」ではなく「疑問詞」
        args = ["(疑問詞)" if a == "(未指定)" else a for a in args]
    inline_neg = False
    if w["pos"] == "M":  # modifier used as a 1-ary predicate
        if lang == "ja":
            p = ja_predicate(w["gloss_ja"])
            if c.neg == 0:
                p, inline_neg = ja_negate(p), True
            tpl = f"Aは{p}"
        else:
            tpl = f"A is {w['gloss_en']}"
    else:
        tpl = w["gloss_" + lang]
        noun = "場所" if lang == "ja" else "place "
        for k, slot in enumerate("ABC"):
            if f"{noun}{slot}" in tpl and k < len(args) and args[k].startswith(noun.strip()):
                tpl = tpl.replace(f"{noun}{slot}", slot)
    conj = False
    if c.tense and lang == "ja" and not c.neg:          # 時制は述語の活用で表す(注記だけだと判定員が現在・未来と読む)
        head, pred = _ja_split_predicate(tpl)
        out_p = ja_inflect(pred, c.tense) if pred else None
        if out_p:
            tpl, conj = head + out_p, True
    pat = re.compile(r"[ABC]" if lang == "ja" else r"\b[ABC]\b")
    if c.neg and c.neg > 0 and lang == "ja":   # スロット否定: その項を「…ではない別のもの」に置き換えて読む(置換の前に行う)
        args = list(args)
        args[c.neg - 1] = f"({args[c.neg - 1]}ではない別のもの)"
    text = pat.sub(lambda m: args["ABC".index(m.group())], tpl)
    if c.neg == 0 and not inline_neg:          # 全体否定(neg は 0 なので `if c.neg` では判定できない)
        text += "、ということはない" if lang == "ja" else " (negated)"
    elif c.neg and lang == "ja":
        text += f"(第{c.neg}項の否定)"
    elif c.neg:
        text += f" (but slot {c.neg} is not {args[c.neg - 1]}, something else)"
    if c.tense and not conj:
        text = f"({TENSE[lang][c.tense]}) {text}"
    if not top:
        if c.conf is not None:
            text += f" @{c.conf}"
        return text
    if c.act == "?" and lang == "ja":
        text += "か"
    out = f"【{ACT[lang][c.act]}】{text}"
    own = 9 if c.conf is None else c.conf
    if eff is not None and eff != own:
        out += f" (確信度{own}、伝播後{eff})" if lang == "ja" else f" (confidence {own}, propagated {eff})"
    elif c.conf is not None:
        out += f" (確信度{own})" if lang == "ja" else f" (confidence {own})"
    return out


def decode(doc: Document, item, lang: str = "ja") -> str:
    if isinstance(item, Clause):
        i = next((k for k, s in enumerate(doc.sentences) if s is item), None)
        return decode_clause(item, doc.d, lang, doc.eff[i] if i is not None else None)
    if isinstance(item, Response):
        return {"y": "はい", "n": "いいえ", "u": "不明"}[item.value] if lang == "ja" else \
            {"y": "yes", "n": "no", "u": "unknown"}[item.value]
    return f"#{item.kind} {item.data}"


# ----------------------------------------------------------------------------- CLI
DEMO = """\
#axl 1 d={hash}
.dab* U1 _ {{kab> U2 kin7}}
?kad U1 kin7 fin3
=y
.mab {{-kqa kin7}} {{nad U2 nab}} @8
!kae U2 kip4 fin1
~lac {{hac kin1 kin2}} {{eqb U1}} @4
.-2kab U1 kin7
.mab {{-kqa kin7 @4}} {{nad U2 kin2}} @8
.hab 5'm 2'm 3'm
.hac 10'min 300'ms
.gab &2026-11-20T10.00 &2026-11-20T11.30
.kad U1 kin7 jin3
"""


def _show(doc: Document, line: str):
    try:
        r = doc.feed(line)
    except AXLError as e:
        print(f"{line}\n  -> {e}")
        return
    if r is None:
        return
    print(line)
    if isinstance(r, Clause):
        print("  ja:", decode(doc, r, "ja"))
        print("  en:", decode(doc, r, "en"))
        print("  canonical:", r.fmt(), " eff_conf:", doc.eff[-1])
        issues = doc.type_issues(r)
        if issues:
            print("  type issues:", "; ".join(issues))
        try:
            ev = doc.evaluate(r)
        except AXLError as e:
            ev = str(e)
        if ev is not None:
            print("  evaluates to:", ev)
    else:
        print("  ", decode(doc, r))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 0
    cmd = argv[1]
    d = Dictionary.load()
    if cmd == "hash":
        print(d.hash)
    elif cmd == "parse":
        _show(Document(d), argv[2])
    elif cmd == "file":
        doc = Document(d)
        with open(argv[2], encoding="utf-8") as f:
            for line in f:
                _show(doc, line.rstrip("\n"))
    elif cmd == "demo":
        doc = Document(d)
        for line in DEMO.format(hash=d.hash).splitlines():
            _show(doc, line)
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))