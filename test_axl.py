import unittest

import axl
from axl import AXLError, Document, Dictionary, Clause, Response, checksum, with_checksum


def doc(**kw):
    return Document(Dictionary.load(), **kw)


class TestBase(unittest.TestCase):
    def test_dictionary_hash(self):
        self.assertEqual(Dictionary.load().hash, "6687")
        self.assertEqual(len(Dictionary.load().words), 351)

    def test_spec_examples_roundtrip(self):
        for line in [
            ".dab* U1 _ {kab> U2 kin7}",
            "?kad U1 kin7 fin3",
            ".mab {-kqa kin7} {nad U2 nab} @8",
            "!kae U2 kip4 fin1",
            "~lac {hac kin1 kin2} {eqb U1} @4",
        ]:
            c = doc().feed(line)
            self.assertIsInstance(c, Clause)
            self.assertEqual(c.fmt(), line)
            self.assertEqual(doc().feed(c.fmt()).fmt(), line)

    def test_response(self):
        self.assertEqual(doc().feed("=y").value, "y")

    def test_attribute_and_list(self):
        c = doc().feed(".kab U1 [kin1 kin2:kqa]")
        self.assertEqual(c.args[1].kind, "list")
        self.assertEqual(c.args[1].items[1].attr, "kqa")

    def test_omitted_trailing_args_are_padded(self):
        c = doc().feed("?kad U1 kin7")
        self.assertEqual(len(c.args), 3)
        self.assertEqual(c.args[2].kind, "empty")
        self.assertEqual(c.fmt(), "?kad U1 kin7")

    def test_empty_middle_arg(self):
        self.assertEqual(doc().feed("?kad U1 _ fin3").fmt(), "?kad U1 _ fin3")

    def test_errors(self):
        for line, code in [(".xyz U1", "unk"), (".kab U1 kin7 extra", "syn"), ("kab U1", "syn"),
                           (".kab U1 {kab U2 kin7", "syn"), (".kab U1 kqa", "syn"),
                           (".kab U1 kin7::foo", "syn"), (".kab U1 kin7:kin", "syn")]:
            with self.assertRaises(AXLError, msg=line) as cx:
                doc().feed(line)
            self.assertEqual(cx.exception.code, code, line)

    def test_checksum(self):
        body = ".kab U1 kin7"
        line = with_checksum(body)
        self.assertEqual(doc().feed(line).fmt(), body)
        bad = body + "|" + ("00" if checksum(body) != "00" else "01")
        with self.assertRaises(AXLError) as cx:
            doc().feed(bad)
        self.assertEqual(cx.exception.code, "chk")
        with self.assertRaises(AXLError):
            doc(strict_checksum=True).feed(body)

    def test_header_hash(self):
        doc().feed("#axl 1 d=6687")
        with self.assertRaises(AXLError) as cx:
            doc().feed("#axl 1 d=0000")
        self.assertEqual(cx.exception.code, "dict")

    def test_define_new_word(self):
        d = doc()
        d.feed('#d xab/2 "AがBを要約する"')
        c = d.feed(".xab U1 kin7")
        self.assertEqual(c.root, "xab")
        with self.assertRaises(AXLError):
            d.feed('#d xab/2 "dup"')

    def test_ref_resolution(self):
        d = doc()
        with self.assertRaises(AXLError) as cx:
            d.feed(".mab %1 {nad U2 kin2}")
        self.assertEqual(cx.exception.code, "ref")


class TestNegationScope(unittest.TestCase):
    def test_scopes(self):
        self.assertEqual(doc().feed(".-kab U1 kin7").neg, 0)
        self.assertEqual(doc().feed(".-2kab U1 kin7").neg, 2)
        self.assertEqual(doc().feed(".-1kab U1 kin7").neg, 1)

    def test_scope_beyond_arity(self):
        with self.assertRaises(AXLError) as cx:
            doc().feed(".-3kab U1 kin7")
        self.assertEqual(cx.exception.code, "syn")

    def test_decode_mentions_slot(self):
        d = doc()
        c = d.feed(".-2kab U1 kin7")
        text = axl.decode(d, c, "ja")
        self.assertIn("第2項", text)
        self.assertIn("データ7ではない別のもの", text)


    def test_whole_negation_flips_evaluation(self):
        d = doc()
        self.assertIs(d.evaluate(d.feed(".hab 5'm 2'm 3'm")), True)
        self.assertIs(d.evaluate(d.feed(".-hab 5'm 2'm 3'm")), False)
        self.assertIsNone(d.evaluate(d.feed(".-2hab 5'm 2'm 3'm")))


class TestConfidence(unittest.TestCase):
    def test_default_and_own(self):
        d = doc()
        self.assertEqual(d.effective_conf(d.feed(".kab U1 kin7")), 9)
        self.assertEqual(d.effective_conf(d.feed(".kab U1 kin7 @6")), 6)

    def test_embedded_min_rule(self):
        d = doc()
        c = d.feed(".mab {-kqa kin7 @4} {nad U2 kin2} @8")
        self.assertEqual(d.eff[-1], 4)
        self.assertEqual(c.conf, 8)

    def test_opaque_predicates_do_not_propagate(self):
        d = doc()
        d.feed(".dab U1 U3 {kab U2 kin7 @2} @8")
        self.assertEqual(d.eff[-1], 8)
        d.feed(".cad U1 {kab U2 kin7 @2} @7")
        self.assertEqual(d.eff[-1], 7)

    def test_reference_propagation(self):
        d = doc()
        d.feed(".kab U1 kin1 @5")
        d.feed(".mab %1 {nad U2 kin2}")
        self.assertEqual(d.eff, [5, 5])

    def test_chain(self):
        d = doc()
        d.feed(".kab U1 kin1 @7")
        d.feed(".mab %1 {nad U2 kin2} @9")
        d.feed(".mab %1 {nad U3 kin3} @6")
        self.assertEqual(d.eff, [7, 7, 6])


class TestTypes(unittest.TestCase):
    def test_slot_mismatch(self):
        d = doc()
        self.assertTrue(d.type_issues(d.feed(".kad U1 kin7 jin3")))
        self.assertTrue(d.type_issues(d.feed(".kab kin7 kin1")))
        self.assertFalse(d.type_issues(d.feed(".kad U1 kin7 fin3")))

    def test_subtype_quantity_is_number(self):
        d = doc()
        self.assertFalse(d.type_issues(d.feed(".hab 5'm 2'm 3'm")))

    def test_annotation_and_declaration(self):
        d = doc()
        self.assertFalse(d.type_issues(d.feed(".kab U1::agt kin7")))
        self.assertTrue(d.type_issues(d.feed(".kab U1::plc kin7")))
        d.feed("#t U2 plc")
        self.assertTrue(d.type_issues(d.feed(".kab U2 kin7")))

    def test_annotation_conflicts_with_noun(self):
        d = doc()
        self.assertTrue(d.type_issues(d.feed(".kab U1 kin7::agt")))

    def test_embedded_clause_checked(self):
        d = doc()
        self.assertTrue(d.type_issues(d.feed(".mab {kad U1 kin7 jin3} {nad U2 kin2}")))

    def test_proposition_slot(self):
        d = doc()
        self.assertFalse(d.type_issues(d.feed(".mab {kab U1 kin7} {nad U2 kin2}")))
        self.assertTrue(d.type_issues(d.feed(".mab kin7 {nad U2 kin2}")))


class TestQuantity(unittest.TestCase):
    def ev(self, line):
        d = doc()
        return d.evaluate(d.feed(line))

    def test_addition_with_conversion(self):
        self.assertIs(self.ev(".hab 5'm 2'm 3'm"), True)
        self.assertIs(self.ev(".hab 5'm 2'm 4'm"), False)
        self.assertIs(self.ev(".hab 1'km 400'm 600'm"), True)

    def test_dimension_mismatch(self):
        with self.assertRaises(AXLError) as cx:
            self.ev(".hab 5'm 2'kg 3'm")
        self.assertEqual(cx.exception.code, "type")

    def test_mul_div_dimensions(self):
        self.assertIs(self.ev(".hae 6'm 2'm 3"), True)
        self.assertIs(self.ev(".hae 7'm 2'm 3"), False)
        self.assertIs(self.ev(".haf 2'm 6'm 3"), True)   # m / 1 = m
        self.assertIs(self.ev(".haf 2 6'm 3'm"), True)   # m / m = 1
        with self.assertRaises(AXLError):                # m * m is not dimensionless
            self.ev(".hae 6 2'm 3'm")

    def test_mul_changes_dimension(self):
        with self.assertRaises(AXLError):
            self.ev(".hae 6'm 2'm 3'm")  # m*m != m

    def test_intervals(self):
        self.assertIs(self.ev(".hab 5..9'ms 2..4'ms 3..5'ms"), True)
        self.assertIsNone(self.ev(".hac 5'm 3..8'm"))
        self.assertIs(self.ev(".hac 10'm 3..8'm"), True)
        self.assertIs(self.ev(".hac 1'm 3..8'm"), False)

    def test_open_interval(self):
        d = doc()
        c = d.feed(".hac 10'm ..5'm")
        self.assertIs(d.evaluate(c), True)
        self.assertEqual(c.fmt(), ".hac 10'm ..5'm")

    def test_unit_conversion_compare(self):
        self.assertIs(self.ev(".hac 10'min 300'ms"), True)
        self.assertIs(self.ev(".lab 1'km 1000'm"), True)

    def test_bad_literals(self):
        for line in [".hac 3-4 1", ".hac 5'zzz 1", ".hac 1'm"]:
            try:
                doc().feed(line)
            except AXLError:
                continue
            else:
                if line == ".hac 1'm":
                    continue  # missing trailing arg is allowed
                self.fail(line)

    def test_division_by_interval_containing_zero(self):
        self.assertIsNone(self.ev(".haf 1 2 -1..1"))


class TestTime(unittest.TestCase):
    def ev(self, line):
        d = doc()
        return d.evaluate(d.feed(line))

    def test_compare_time_points(self):
        self.assertIs(self.ev(".hac &2026-11-21 &2026-11-20"), True)
        self.assertIs(self.ev(".hac &2026-11-20 &2026-11-21"), False)

    def test_precedes_follows(self):
        self.assertIs(self.ev(".gab &2026-11-20T10.00 &2026-11-20T11.30"), True)
        self.assertIs(self.ev(".gac &2026-11-20T10.00 &2026-11-20T11.30"), False)

    def test_time_interval(self):
        d = doc()
        c = d.feed(".gab &2026-11-20..&2026-11-22 &2026-11-25")
        self.assertTrue(c.args[0].interval)
        self.assertIs(d.evaluate(c), True)
        self.assertIsNone(self.ev(".gab &2026-11-20..&2026-11-27 &2026-11-25"))

    def test_time_vs_quantity_mismatch(self):
        with self.assertRaises(AXLError):
            self.ev(".hac &2026-11-21 5'm")

    def test_time_roundtrip(self):
        line = ".gab &2026-11-20T10.00.30 &2026-11-20T11.30"
        self.assertEqual(doc().feed(line).fmt(), line)


class TestDecode(unittest.TestCase):
    def test_ja_en(self):
        d = doc()
        c = d.feed(".dab* U1 _ {kab> U2 kin7}")
        ja, en = axl.decode(d, c, "ja"), axl.decode(d, c, "en")
        for s in ("U1", "U2", "データ7"):
            self.assertIn(s, ja)
        self.assertIn("data7", en)

    def test_place_not_doubled(self):
        d = doc()
        c = d.feed("?kad U1 kin7 fin3")
        self.assertIn("場所3", axl.decode(d, c, "ja"))
        self.assertNotIn("場所場所", axl.decode(d, c, "ja"))

    def test_propagated_confidence_shown(self):
        d = doc()
        c = d.feed(".mab {-kqa kin7 @4} {nad U2 kin2} @8")
        self.assertIn("伝播後4", axl.decode(d, c, "ja"))

class TestJaTense(unittest.TestCase):
    def test_inflect(self):
        cases = [("決定する", "<", "決定した"), ("決定する", "*", "決定している"), ("決定する", "^", "決定してしまった"),
                 ("決定する", ">", "決定するだろう"), ("食べる", "<", "食べた"), ("待つ", "<", "待った"),
                 ("好む", "<", "好んだ"), ("聞く", "<", "聞いた"), ("防ぐ", "<", "防いだ"), ("知っている", "<", "知っていた"),
                 ("終わる", "<", "終わった"), ("小さい", "<", "小さかった")]
        for p, t, want in cases:
            self.assertEqual(axl.ja_inflect(p, t), want, (p, t))

    def test_decode_conjugates(self):
        d = doc()
        c = d.feed(".kab< U1 kin7")
        self.assertIn("計算した", axl.decode(d, c, "ja"))
        self.assertNotIn("(過去)", axl.decode(d, c, "ja"))


if __name__ == "__main__":
    unittest.main()

class TestDecodeJa(unittest.TestCase):
    def ja(self, line):
        d = doc()
        return axl.decode(d, d.feed(line), "ja")

    def test_modifier_as_predicate(self):
        self.assertIn("U2は健康だ", self.ja(".bqb U2"))
        self.assertIn("U1は疲れている", self.ja(".bqf U1"))
        self.assertIn("水は冷たい", self.ja(".oqb oic"))
        self.assertIn("市場は不安定だ", self.ja(".mqf pie"))
        self.assertNotIn("「", self.ja(".bqb U2"))

    def test_negated_modifier(self):
        self.assertIn("U1は疲れていない", self.ja(".-bqf U1"))
        self.assertIn("水は冷たくない", self.ja(".-oqb oic"))
        self.assertIn("予算は十分ではない", self.ja(".-hqe pid"))
        self.assertNotIn("ということはない", self.ja(".-bqf U1"))
        self.assertIn("ということはない", self.ja(".-cad U3 cid"))

    def test_question_marks(self):
        self.assertTrue(self.ja("?oqb oic").endswith("か"))
        self.assertIn("(疑問詞)", self.ja("?cab U2"))
        self.assertIn("(未指定)", self.ja(".cab U2"))

    def test_embed_modifier(self):
        self.assertIn("「水は冷たい」", self.ja(".cad U4 {oqb oic}"))
