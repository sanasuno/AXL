import json
import os
import re
import tempfile
import unittest

import axl
import optimize_roots as opt

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
except ImportError:  # pragma: no cover
    Tokenizer = None

PRIMED_M = ["dwz", "dxq", "dvj"]   # modifier roots in domain d that the synthetic tokenizer knows well
PRIMED_P = ["dhz", "dgq"]          # predicate roots in domain d


def train_tokenizer(path):
    corpus = []
    for r in PRIMED_M:
        corpus += [f".kab U1 kin7:{r}", f"{{-{r} U1}}"] * 300
    for r in PRIMED_P:
        corpus += [f".{r} U1 kin7", f"{{{r} U1 kin7}}"] * 300
    words = opt.load_dict(axl.DEFAULT_DICT)["words"]
    corpus += [w["gloss_en"] for w in words] * 2
    corpus += [f".{w['root']} U1 kin7" for w in words]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=[],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer)
    tok.save(path)


@unittest.skipIf(Tokenizer is None, "tokenizers not installed")
class TestOptimize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tokpath = os.path.join(cls.tmp.name, "tokenizer.json")
        train_tokenizer(cls.tokpath)
        cls.backend = opt.make_backend("hf:" + cls.tokpath)
        cls.data = opt.load_dict(axl.DEFAULT_DICT)
        cls.words = cls.data["words"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_opt(self, **kw):
        kw.setdefault("mode", "class")
        kw.setdefault("pinned", opt.LEGACY)
        return opt.optimize(self.words, self.backend, **kw)

    def check_invariants(self, new_words, mapping, pinned=opt.LEGACY):
        self.assertEqual(len(new_words), 351)
        self.assertEqual(len({w["root"] for w in new_words}), 351)
        old = {w["root"]: w for w in self.words}
        for o, n in mapping.items():
            self.assertEqual(n[0], old[o]["domain"])
            self.assertIn(n[1], opt.POS_RANGE[old[o]["pos"]])
            self.assertRegex(n, r"^[a-z]{3}$")
        for r in pinned:
            self.assertEqual(mapping[r], r)
        reserved = opt.reserved_roots()
        for n in mapping.values():
            self.assertTrue(n not in reserved or n in pinned)

    def test_invariants_and_not_worse(self):
        new, mp, before, after = self.run_opt()
        self.check_invariants(new, mp)
        self.assertLessEqual(sum(after.values()), sum(before.values()))

    def test_cheap_roots_are_found(self):
        new, mp, before, after = self.run_opt()
        d_mods = {mp[w["root"]] for w in self.words if w["domain"] == "d" and w["pos"] == "M"}
        for r in PRIMED_M:
            self.assertIn(r, d_mods)
            self.assertEqual(after[r], 1.0)
        self.assertLess(sum(after.values()), sum(before.values()))

    def test_loads_as_dictionary_and_types_follow(self):
        new, mp, before, after = self.run_opt()
        out = {"meta": {**self.data["meta"], "dict_hash": axl.hash_words(new)},
               "types": opt.remap_types(self.data, mp), "words": new}
        path = os.path.join(self.tmp.name, "new.json")
        opt.write_json(path, out)
        d = axl.Dictionary.load(path)
        for k in d.slot_types:
            self.assertIn(k, d.words)
        for k in d.noun_types:
            self.assertIn(k, d.words)

    def test_mode_letter_keeps_class(self):
        new, mp, before, after = self.run_opt(mode="letter")
        self.check_invariants(new, mp)
        for o, n in mp.items():
            self.assertEqual(o[:2], n[:2])

    def test_release_legacy(self):
        new, mp, before, after = self.run_opt(pinned=[])
        self.check_invariants(new, mp, pinned=[])
        self.assertLessEqual(sum(after.values()), sum(before.values()))

    def test_avoid_english(self):
        avoid = set(PRIMED_M)
        new, mp, *_ = self.run_opt(avoid=avoid)
        self.assertFalse(avoid & {mp[w["root"]] for w in self.words})

    def test_weights_give_best_root_to_frequent_word(self):
        group = [w["root"] for w in self.words if w["domain"] == "d" and w["pos"] == "M"]
        heavy = group[-1]
        new, mp, before, after = self.run_opt(weights={heavy: 1000.0})
        self.assertEqual(after[mp[heavy]], min(after[mp[g]] for g in group))

    def test_rewrite_roundtrip(self):
        new, mp, before, after = self.run_opt()
        old_d = axl.Dictionary.load(axl.DEFAULT_DICT)
        out = {"meta": {**self.data["meta"], "dict_hash": axl.hash_words(new)},
               "types": opt.remap_types(self.data, mp), "words": new}
        path = os.path.join(self.tmp.name, "new2.json")
        opt.write_json(path, out)
        new_d = axl.Dictionary.load(path)
        mapping = {k: v for k, v in mp.items() if k != v}

        lines = [f"#axl 1 d={old_d.hash}",
                 ".dab* U1 _ {kab> U2 kin7}",
                 axl.with_checksum(".mab {-kqa kin7 @4} {nad U2 kin2} @8"),
                 "=y",
                 "?kad U1 kin7 fin3",
                 ".-2kab U1 kin7:kqa",
                 ".hab 5'm 2'm 3'm",
                 ".mab {-dqa kin7} {nad U2 nab}"]
        # use roots that really moved, so the test is not vacuous
        moved = [o for o in mapping if old_d.words[o]["pos"] == "M" and o[0] == "d"]
        self.assertTrue(moved)
        lines.append(f".kab U1 kin7:{moved[0]}")

        new_lines = opt.rewrite_lines(lines, old_d, new_d.hash, mapping)
        self.assertIn(f"d={new_d.hash}", new_lines[0])
        self.assertNotEqual(lines[-1], new_lines[-1])

        od, nd = axl.Document(old_d), axl.Document(new_d)
        for a, b in zip(lines, new_lines):
            ra, rb = od.feed(a), nd.feed(b)  # new text must parse, checksums must verify
            if isinstance(ra, axl.Clause):
                self.assertEqual(axl.decode(od, ra, "ja"), axl.decode(nd, rb, "ja"))
                self.assertEqual(axl.decode(od, ra, "en"), axl.decode(nd, rb, "en"))
                self.assertEqual(len(od.type_issues(ra)), len(nd.type_issues(rb)))
                self.assertEqual(od.evaluate(ra), nd.evaluate(rb))
        self.assertEqual(od.eff, nd.eff)

    def test_cli_end_to_end(self):
        out_dir = os.path.join(self.tmp.name, "cli")
        opt.main(["optimize", "--tokenizer", "hf:" + self.tokpath, "--allow-english", "--out-dir", out_dir])
        files = os.listdir(out_dir)
        self.assertIn("report.md", files)
        self.assertIn("mapping.csv", files)
        newdict = next(f for f in files if f.startswith("axl_dict_"))
        mig = next(f for f in files if f.startswith("migration_"))
        src = os.path.join(self.tmp.name, "in.axl")
        old_hash = axl.Dictionary.load().hash
        opt.write_text(src, f"#axl 1 d={old_hash}\n.dab* U1 _ {{kab> U2 kin7}}\n.kab U1 kin7:kqa\n")
        dst = os.path.join(self.tmp.name, "out.axl")
        opt.main(["rewrite", src, "--new", os.path.join(out_dir, newdict),
                  "--map", os.path.join(out_dir, mig), "-o", dst])
        new_d = axl.Dictionary.load(os.path.join(out_dir, newdict))
        doc = axl.Document(new_d)
        res = doc.feed_text(opt.read_text(dst))
        self.assertEqual(len(res), 3)
        # wrong map is rejected
        with self.assertRaises(SystemExit):
            opt.main(["rewrite", src, "--old", os.path.join(out_dir, newdict),
                      "--new", os.path.join(out_dir, newdict), "--map", os.path.join(out_dir, mig)])

    def test_freq(self):
        src = os.path.join(self.tmp.name, "f.axl")
        opt.write_text(src, ".kab U1 kin7\n.kab U2 kin1:kqa\n.mab {-kqa kin7} {nad U2 kin2}\nbad line\n")
        out = os.path.join(self.tmp.name, "freq.json")
        opt.main(["freq", src, "-o", out])
        freq = opt.load_dict(out)
        self.assertEqual(freq["kab"], 2)
        self.assertEqual(freq["kin"], 4)
        self.assertEqual(freq["kqa"], 2)

    def test_measure_runs(self):
        opt.main(["measure", "--tokenizer", "hf:" + self.tokpath])


class FakeBackend(opt.Backend):
    """Pseudo-random token costs, with every root containing 'hab' made expensive so it must be renamed."""
    name = "fake"

    def count(self, text):
        import zlib
        return len(text) + zlib.crc32(text.encode()) % 3 + (3 if "hab" in text else 0)


class TestCanon(unittest.TestCase):
    def test_evaluation_survives_renaming(self):
        data = opt.load_dict(axl.DEFAULT_DICT)
        new, mp, *_ = opt.optimize(data["words"], FakeBackend(), "class", opt.LEGACY)
        self.assertNotEqual(mp["hab"], "hab")  # the case that used to break evaluate()
        canon = {mp[o]: o for o in mp if mp[o] != o}
        out = {"meta": {**data["meta"], "dict_hash": axl.hash_words(new)},
               "types": opt.remap_types(data, mp), "canon": canon, "words": new}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.json")
            opt.write_json(path, out)
            d = axl.Dictionary.load(path)
        old_d = axl.Dictionary.load(axl.DEFAULT_DICT)
        mapping = {k: v for k, v in mp.items() if k != v}
        for line, want in [(".hab 5'm 2'm 3'm", True), (".hab 5'm 2'm 4'm", False),
                           (".gab &2026-11-20 &2026-11-21", True), (".hac 10'min 300'ms", True)]:
            new_line = opt.rewrite_lines([line], old_d, d.hash, mapping)[0]
            doc = axl.Document(d)
            self.assertIs(doc.evaluate(doc.feed(new_line)), want, new_line)
    @unittest.skipIf(Tokenizer is None, "tokenizers not installed")
    def test_cli_writes_canon(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = os.path.join(tmp, "tokenizer.json")
            train_tokenizer(tok)
            opt.main(["optimize", "--tokenizer", "hf:" + tok, "--allow-english", "--out-dir", tmp])
            files = os.listdir(tmp)
            d = axl.Dictionary.load(os.path.join(tmp, next(f for f in files if f.startswith("axl_dict_"))))
            mig = opt.load_dict(os.path.join(tmp, next(f for f in files if f.startswith("migration_"))))
            for old, new in mig["map"].items():
                self.assertEqual(d.canon(new), old)


if __name__ == "__main__":
    unittest.main()
