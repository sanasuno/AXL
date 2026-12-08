import csv
import importlib.util
import json
import os
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import axl
import eval_axl as ev
import optimize_roots as opt


class FakeBackend(opt.Backend):
    """Pseudo-random token costs; roots containing 'hab' are expensive, so hab must be renamed."""
    name = "fake"

    def count(self, text):
        return len(text) + zlib.crc32(text.encode()) % 3 + (3 if "hab" in text else 0)


def load_builder():
    spec = importlib.util.spec_from_file_location("build_testset", os.path.join(ev.DATA_DIR, "build_testset.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_conditions(tmp):
    """Write an optimized dialect (dict + migration + canon) and a conditions file; return its path."""
    data = opt.load_dict(axl.DEFAULT_DICT)
    new, mp, *_ = opt.optimize(data["words"], FakeBackend(), "class", opt.LEGACY)
    assert mp["hab"] != "hab"
    new_hash = axl.hash_words(new)
    out = {"meta": {**data["meta"], "dict_hash": new_hash}, "types": opt.remap_types(data, mp),
           "canon": {mp[o]: o for o in mp if mp[o] != o}, "words": new}
    opt.write_json(os.path.join(tmp, "d.json"), out)
    opt.write_json(os.path.join(tmp, "m.json"), {"from": axl.Dictionary.load().hash, "to": new_hash,
                                                 "map": {k: v for k, v in mp.items() if k != v}})
    path = os.path.join(tmp, "conds.json")
    opt.write_json(path, [{"name": "v0.1"}, {"name": "opt", "dict": "d.json", "map": "m.json"}])
    return path


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = ev.read_jsonl(ev.TESTSET)
        cls.shots = ev.read_jsonl(ev.FEWSHOT)
        cls.d = axl.Dictionary.load()

    def test_sizes_and_balance(self):
        self.assertGreaterEqual(len(self.test), 100)
        cats = {}
        for r in self.test:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        self.assertEqual(len(cats), 11)
        self.assertGreaterEqual(min(cats.values()), 6)

    def test_gold_is_valid_canonical_and_type_clean(self):
        for r in self.test + self.shots:
            for line in [r["gold"]] + r["alts"]:
                doc = axl.Document(self.d)
                for c in r["ctx"]:
                    doc.feed(c["axl"])
                res = doc.feed(line)
                if isinstance(res, axl.Clause):
                    self.assertEqual(res.fmt(), line, r["id"])
                    self.assertEqual(doc.type_issues(res), [], r["id"])
                    if r.get("eval"):
                        self.assertIs(doc.evaluate(res), True, r["id"])

    def test_no_overlap_between_test_and_fewshot(self):
        self.assertFalse({r["ja"] for r in self.test} & {r["ja"] for r in self.shots})
        self.assertFalse({r["gold"] for r in self.test} & {r["gold"] for r in self.shots})
        self.assertEqual(len({r["id"] for r in self.test}), len(self.test))

    def test_jsonl_matches_builder(self):
        b = load_builder()
        self.assertEqual(b.validate(b.TEST, "T"), self.test)
        self.assertEqual(b.validate(b.FEWSHOT, "F"), self.shots)

    def test_features_covered(self):
        golds = " ".join(r["gold"] for r in self.test)
        for needle in (" @", "{", "-1", "-2", "%1", "=y", "=n", "=u", "'km", "&2026", " _ ", "!-", "~lac", "*", "^"):
            self.assertIn(needle, golds, needle)


class TestPrompts(unittest.TestCase):
    def test_spec_lists_every_root_and_is_deterministic(self):
        cond = ev.Condition("v0.1")
        shots = ev.read_jsonl(ev.FEWSHOT)[:10]
        a = ev.system_prompt(cond, "encode", shots)
        self.assertEqual(a, ev.system_prompt(cond, "encode", shots))
        for root in cond.dict.words:
            self.assertIn(root, a)
        for s in ("U1=私", "# タスク: encode", "## 例", "@9"):
            self.assertIn(s, a)
        self.assertEqual(a.count("\nAXL: ") + a.count("\n  AXL: "), len(shots) + sum(len(s["ctx"]) for s in shots))
        dec = ev.system_prompt(cond, "decode", shots)
        self.assertIn("# タスク: decode", dec)
        # encode examples go Japanese -> AXL, decode examples AXL -> Japanese
        e0, d0 = a[a.index("## 例"):], dec[dec.index("## 例"):]
        self.assertIn(f"日本語: {shots[0]['ja']}\nAXL: {shots[0]['gold']}", e0)
        self.assertIn(f"AXL: {shots[0]['gold']}\n日本語: {shots[0]['ja']}", d0)

    def test_optimized_condition_uses_its_own_roots_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = ev.load_conditions(make_conditions(tmp))[1]
            shots = ev.read_jsonl(ev.FEWSHOT)[:10]
            text = ev.system_prompt(cond, "encode", shots)
            for root in cond.dict.words:
                self.assertIn(root, text)
            # the grammar examples must have been translated too
            self.assertIn(cond.mapping.get("oqb", "oqb") + " " + cond.mapping.get("oic", "oic"), text)
            # few-shot gold must be in the new dialect and parse there
            for ex in shots:
                ctx, gold, _ = ev.item_lines(cond, ex)
                doc = axl.Document(cond.dict)
                for l in ctx:
                    doc.feed(l)
                self.assertIsNotNone(doc.feed(gold))

    def test_condition_requires_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_conditions(tmp)
            with self.assertRaises(SystemExit):
                ev.Condition("x", os.path.join(tmp, "d.json"))

    def test_extract_axl(self):
        for text, want in [
            (".oqb oic", ".oqb oic"),
            ("```\n.oqb oic\n```", ".oqb oic"),
            ("AXL: .oqb oic", ".oqb oic"),
            ("次のとおりです。\n`?bqf U2`\n説明...", "?bqf U2"),
            ("  =y  ", "=y"),
            ("- `.oqb oic`", ".oqb oic"),
            ("**AXL:** `.oqb oic`", ".oqb oic"),
            ("1. ?bqf U2", "?bqf U2"),
            ("わかりません", None),
            ("", None),
        ]:
            self.assertEqual(ev.extract_axl(text), want, text)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.cond = ev.Condition("v0.1")

    def score(self, golds, out, item=None, ctx=()):
        return ev.score_encode(self.cond, item or {}, list(ctx), golds, out)[0]

    def test_exact_and_partial(self):
        g = [".dab< U3 _ {bqf U1}"]
        self.assertTrue(self.score(g, ".dab< U3 _ {bqf U1}")["exact"])
        self.assertTrue(self.score(g, ".dab< U3 _ {bqf U1}")["exact"])  # trailing _ is the same sentence
        m = self.score(g, ".dab< U3 _ {bqf U2}")
        self.assertFalse(m["exact"])
        self.assertTrue(m["pred"] and m["tense"] and m["neg"])
        self.assertAlmostEqual(m["args"], 0.5)  # slots 1 and 2 are filled: one matches; empty slot 3 is not counted
        self.assertEqual(self.score([".bqf U1"], ".bqf U1")["args"], 1.0)
        self.assertEqual(self.score([".bqf U1"], ".bqf U2")["args"], 0.0)

    def test_alternative_golds(self):
        golds = [".cab U1 {bqf U1}", ".caa U1 {bqf U1}"]
        self.assertTrue(self.score(golds, ".caa U1 {bqf U1}")["exact"])
        self.assertFalse(self.score(golds, ".cac U1 {bqf U1}")["exact"])

    def test_negation_and_tense_distinguished(self):
        g = [".-2jaf U1 U3"]
        self.assertFalse(self.score(g, ".-jaf U1 U3")["exact"])
        self.assertFalse(self.score(g, ".jaf U1 U3")["neg"])
        self.assertFalse(self.score([".cac< U1 cid"], ".cac U1 cid")["tense"])

    def test_confidence_relaxed(self):
        g = [".maj> cid @6"]
        m = self.score(g, ".maj> cid @7")
        self.assertFalse(m["exact"])
        self.assertTrue(m["relaxed"])
        self.assertFalse(self.score(g, ".maj> cid @9")["relaxed"])
        self.assertTrue(self.score([".hqe pid @9"], ".hqe pid")["exact"])  # missing @ means @9

    def test_parse_failures_and_meta(self):
        self.assertEqual(self.score([".bqf U1"], "わかりません")["err"], "no_axl")
        self.assertIn("unk", self.score([".bqf U1"], ".zzz U1")["err"])
        self.assertFalse(self.score([".bqf U1"], ".bqf U1 extra")["parse"])
        self.assertEqual(self.score([".bqf U1"], "#err syn 3")["err"], "meta_line")

    def test_type_violation_flagged(self):
        m = self.score([".kad U1 kin7 fin3"], ".kad U1 kin7 jin3")
        self.assertTrue(m["parse"])
        self.assertFalse(m["type_ok"])

    def test_response(self):
        self.assertTrue(self.score(["=y"], "=y")["exact"])
        self.assertFalse(self.score(["=y"], "=n")["exact"])
        self.assertFalse(self.score(["=y"], ".bqf U1")["exact"])

    def test_numeric_eval(self):
        item = {"eval": True}
        self.assertTrue(self.score([".hab 7 3 4"], ".hab 7 3 4", item)["eval"])
        m = self.score([".hab 7 3 4"], ".hab 8 3 4", item)
        self.assertFalse(m["eval"])
        self.assertFalse(m["exact"])
        # a different but equivalent encoding: not an exact match, yet the claim evaluates true
        m = self.score([".hac 10'min 30's"], ".hac 600's 30's", item)
        self.assertTrue(m["eval"] and not m["exact"])
        self.assertIsNone(self.score([".bqf U1"], ".bqf U1")["eval"])

    def test_context_reference(self):
        ctx = [".mah< U3 mie"]
        self.assertTrue(self.score([".mab %1 {eag< U1 mie}"], ".mab %1 {eag< U1 mie}", ctx=ctx)["exact"])
        m = self.score([".mab %1 {eag< U1 mie}"], ".mab %1 {eag< U1 mie}")  # no context: %1 unresolved
        self.assertFalse(m["parse"])


class TestStripReasoning(unittest.TestCase):
    def test_cases(self):
        f = ev.strip_reasoning
        self.assertEqual(f(".oqb oic"), ".oqb oic")
        self.assertEqual(f("<think>?x\n</think>\n.oqb oic"), ".oqb oic")
        self.assertEqual(f("a<think>1</think>b<think>2</think>c"), "abc")
        self.assertEqual(f("途中の考え\n</think>\n水は冷たい。"), "水は冷たい。")
        self.assertEqual(f("<think>\n途中で打ち切られた"), "")
        self.assertEqual(f("  \n 答え \n"), "答え")
        self.assertEqual(f("<|channel>thought\n考え中<channel|>.oqb oic"), ".oqb oic")
        self.assertEqual(f("<|channel>thought\n打ち切り"), "")
        self.assertEqual(f("考え\n<channel|>.oqb oic"), ".oqb oic")


class TestStats(unittest.TestCase):
    def test_bootstrap(self):
        v = [1.0] * 40 + [0.0] * 60
        lo, hi = ev.boot_ci(v)
        self.assertEqual((lo, hi), ev.boot_ci(v))  # deterministic
        self.assertLess(lo, 0.4)
        self.assertGreater(hi, 0.4)
        self.assertLess(hi - lo, 0.25)
        self.assertEqual(ev.boot_ci([0.5]), (0.5, 0.5))

    def test_paired_diff(self):
        a = {i: 0.0 for i in range(50)}
        b = {i: 1.0 for i in range(50)}
        d, lo, hi = ev.paired_boot_diff(a, b)
        self.assertEqual((d, lo, hi), (1.0, 1.0, 1.0))

    def test_mcnemar(self):
        a = {i: False for i in range(5)}
        b = {i: True for i in range(5)}
        self.assertEqual(ev.mcnemar_exact(a, b), (5, 0, 0.0625))
        a = {0: True, 1: True, 2: True, 3: False, 4: False, 5: False}
        b = {0: False, 1: False, 2: False, 3: True, 4: True, 5: True}
        self.assertEqual(ev.mcnemar_exact(a, b)[2], 1.0)
        self.assertEqual(ev.mcnemar_exact({0: True}, {0: True})[2], 1.0)

    def test_kappa(self):
        self.assertEqual(ev.qw_kappa([(0, 0), (1, 1), (2, 2), (2, 2)]), 1.0)
        self.assertLess(ev.qw_kappa([(0, 2), (2, 0), (1, 1), (0, 2)]), 0)
        self.assertTrue(ev.qw_kappa([]) != ev.qw_kappa([]))  # nan


class TestMockRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.conds = make_conditions(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_mock(self, url, out, extra=()):
        path = os.path.join(self.tmp.name, out)
        ev.main(["run", "--url", url, "--conditions", self.conds, "--out", path, "--workers", "4", *extra])
        return path, ev.read_jsonl(path)

    def test_oracle_is_perfect_in_both_dialects(self):
        _, recs = self.run_mock("mock", "oracle.jsonl")
        self.assertEqual(len(recs), 2 * 109)
        for r in recs:
            e = r["enc"]
            self.assertTrue(e["parse"] and e["type_ok"] and e["exact"] and e["relaxed"], (r["cond"], r["id"], e))
            self.assertTrue(e["pred"] and e["act"] and e["neg"] and e["tense"] and e["conf"])
            self.assertEqual(e["args"], 1.0)
            if r["has_eval"]:
                self.assertTrue(e["eval"], (r["cond"], r["id"]))  # needs the canon fix after renaming 'hab'
            for k in ("sem_enc", "sem_dec", "sem_rt"):
                self.assertIn(r[k]["score"], (0, 1, 2))
        self.assertEqual({r["dict_hash"] for r in recs if r["cond"] == "opt"} & {r["dict_hash"] for r in recs if r["cond"] == "v0.1"}, set())

    def test_the_dialects_really_differ(self):
        _, recs = self.run_mock("mock", "diff.jsonl", ["--limit", "30"])
        by = {(r["cond"], r["id"]): r["gold"] for r in recs}
        self.assertTrue(any(by[("v0.1", i)] != by[("opt", i)] for _, i in by))

    def test_errors_are_detected(self):
        _, recs = self.run_mock("mock:0.4", "err.jsonl")
        for c in ("v0.1", "opt"):
            rs = [r for r in recs if r["cond"] == c]
            exact = sum(r["enc"]["exact"] for r in rs) / len(rs)
            parse = sum(r["enc"]["parse"] for r in rs) / len(rs)
            self.assertTrue(0.45 < exact < 0.75, exact)
            self.assertLess(parse, 1.0)
            failed = [r for r in rs if not r["enc"]["parse"]]
            self.assertTrue(failed)
            for r in failed:  # a failed encode can only score 0 on the round trip
                self.assertEqual(r["sem_rt"]["score"], 0)

    def test_task_selection_and_filters(self):
        _, recs = self.run_mock("mock", "sel.jsonl", ["--tasks", "encode", "--no-judge", "--categories", "negation,state"])
        self.assertTrue(recs)
        self.assertEqual({r["category"] for r in recs}, {"negation", "state"})
        for r in recs:
            self.assertNotIn("dec", r)
            self.assertNotIn("rt", r)
            self.assertNotIn("sem_enc", r)

    def test_report_and_audit(self):
        path, recs = self.run_mock("mock:0.2", "rep.jsonl")
        out = os.path.join(self.tmp.name, "report.md")
        ev.main(["report", path, "--conditions", self.conds, "--tokenizer", "char", "-o", out])
        text = opt.read_text(out)
        for s in ("## 1. 主要指標", "## 2. 合格基準", "## 3. 条件の対応比較", "McNemar", "## 4. カテゴリ別",
                  "## 5. トークン効率", "## 6. 誤りの例", "v0.1", "opt", "損益分岐"):
            self.assertIn(s, text, s)
        # audit round trip: human == judge  ->  perfect agreement
        csv_path = os.path.join(self.tmp.name, "audit.csv")
        ev.main(["audit-export", path, "-n", "20", "-o", csv_path])
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 20)
        for r in rows:
            r["human_score"] = r["judge_score"]
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        ev.main(["audit-agree", csv_path])

    def test_report_single_condition_numbers_sections_consecutively(self):
        path = os.path.join(self.tmp.name, "single.jsonl")
        ev.main(["run", "--url", "mock", "--out", path, "--limit", "20"])
        out = os.path.join(self.tmp.name, "single.md")
        ev.main(["report", path, "-o", out])
        text = opt.read_text(out)
        self.assertIn("## 3. カテゴリ別", text)
        self.assertNotIn("対応比較", text)

    def test_token_break_even_math(self):
        recs = ev.read_jsonl(os.path.join(self.tmp.name, "oracle.jsonl"))
        conds = {c.name: c for c in ev.load_conditions(self.conds)}

        class Fixed(opt.Backend):
            name = "fixed"

            def count(self, text):  # Japanese costs 3/char-group, AXL 1/word, spec costs 1000
                if text.startswith("# タスク"):
                    return 1000
                return 10 if any("぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" for ch in text) else 4

        text = ev.build_report(recs, conds, Fixed(), 10, ev.read_jsonl(ev.TESTSET), ev.read_jsonl(ev.FEWSHOT), dict(ev.THRESHOLDS))
        self.assertIn("| 1000 | 10.0 | 4.0 | +6.0 | 167 |", text)  # 1000 / 6 = 166.7


class StubHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible server: answers encode with the gold line, judge with SCORE: 2."""
    gold = {}
    hits = 0
    mode = ""  # "", "think", "stray", "unclosed": how a reasoning model would wrap its answer
    fail_first = False
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = json.dumps({"data": [{"id": "stub"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        with cls.lock:
            cls.hits += 1
            if cls.fail_first:
                cls.fail_first = False
                self.send_response(500)
                self.end_headers()
                return
        msgs = body["messages"]
        system, user = msgs[0]["content"], msgs[-1]["content"]
        if "# タスク: judge" in system:
            text = "SCORE: 2\nok"
        elif "# タスク: encode" in system:
            ja = user.rsplit("日本語: ", 1)[-1].strip()
            text = cls.gold[ja]
            text = {"think": "<think>\n?bqf U9\n.zzz x\n</think>\n\n" + text,
                    "stray": "考え中。\n?bqf U9\n</think>\n" + text,
                    "unclosed": "<think>\n.zzz まだ考えている"}.get(cls.mode, text)
        else:
            text = "テスト訳"
        fin = "length" if cls.mode == "unclosed" else "stop"
        data = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": fin}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 7}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestHttpClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        StubHandler.gold = {r["ja"]: r["gold"] for r in ev.read_jsonl(ev.TESTSET)}
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        StubHandler.hits = 0
        StubHandler.fail_first = False
        StubHandler.mode = ""

    def tearDown(self):
        StubHandler.mode = ""

    def test_reasoning_is_stripped_before_scoring(self):
        msgs = [{"role": "system", "content": "# タスク: encode"}, {"role": "user", "content": "日本語: 水は冷たい。"}]
        for mode, want in (("", ".oqb oic"), ("think", ".oqb oic"), ("stray", ".oqb oic"), ("unclosed", "")):
            StubHandler.mode = mode
            out = ev.ChatClient(self.url, "m").chat(msgs)
            self.assertEqual(out["text"], want, mode)
            self.assertEqual(ev.extract_axl(out["text"]), want or None, mode)

    def test_check_command(self):
        import contextlib
        import io
        for mode, must in (("", "大きな問題は見つかりませんでした"), ("unclosed", "打ち切られています")):
            StubHandler.mode = mode
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ev.main(["check", "--url", self.url, "--model", "stub"])
            self.assertIn(must, buf.getvalue(), mode)

    def test_client_parses_usage_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ev.Cache(os.path.join(tmp, "c.jsonl"))
            c = ev.ChatClient(self.url, "m", cache=cache)
            msgs = [{"role": "system", "content": "# タスク: decode"}, {"role": "user", "content": "x"}]
            a = c.chat(msgs)
            self.assertEqual((a["text"], a["prompt_tokens"], a["completion_tokens"], a["cached"]), ("テスト訳", 100, 7, False))
            b = c.chat(msgs)
            self.assertTrue(b["cached"])
            self.assertEqual(StubHandler.hits, 1)
            self.assertEqual(ev.Cache(os.path.join(tmp, "c.jsonl")).get(next(iter(cache.data)))["text"], "テスト訳")  # persisted
            c.chat(msgs, run=1)  # a different run index is a different sample
            self.assertEqual(StubHandler.hits, 2)

    def test_client_retries_on_server_error(self):
        StubHandler.fail_first = True
        c = ev.ChatClient(self.url, "m")
        out = c.chat([{"role": "system", "content": "# タスク: decode"}, {"role": "user", "content": "x"}])
        self.assertEqual(out["text"], "テスト訳")
        self.assertEqual(StubHandler.hits, 2)

    def test_full_run_over_http_and_resume_from_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["run", "--url", self.url, "--limit", "12", "--cache", os.path.join(tmp, "cache.jsonl"),
                    "--out", os.path.join(tmp, "r.jsonl"), "--workers", "3"]
            ev.main(args)
            first = StubHandler.hits
            recs = ev.read_jsonl(os.path.join(tmp, "r.jsonl"))
            self.assertEqual(len(recs), 12)
            self.assertTrue(all(r["enc"]["exact"] for r in recs))
            self.assertTrue(all(r["sem_rt"]["score"] == 2 for r in recs))
            self.assertTrue(all(r["usage"]["prompt"] > 0 for r in recs))
            self.assertGreater(first, 12 * 3)  # encode + decode + roundtrip + judges
            ev.main(args)  # identical re-run: everything comes from the cache
            self.assertEqual(StubHandler.hits, first)


if __name__ == "__main__":
    unittest.main()
