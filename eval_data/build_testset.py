#!/usr/bin/env python3
"""Build and validate eval_data/testset.jsonl and fewshot.jsonl (general conversation).

Conventions: U1=私(話し手) U2=あなた(聞き手) U3=田中さん U4=佐藤さん.
Every gold line is checked: it must parse with the v0.1 dictionary, be in canonical form, have no
type issues, and (for numeric items) evaluate to True.  Test and few-shot sets must not overlap.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import axl  # noqa: E402


def I(cat, ja, gold, **opts):
    return dict(category=cat, ja=ja, gold=gold, **opts)


TEST = [
    # ---- state: modifier used as a 1-ary predicate
    I("state", "水は冷たい。", ".oqb oic"),
    I("state", "火は熱い。", ".oqa oid"),
    I("state", "私は疲れている。", ".bqf U1"),
    I("state", "あなたは健康だ。", ".bqb U2"),
    I("state", "田中さんは若い。", ".bqe U3"),
    I("state", "計画は重要だ。", ".cqe cid"),
    I("state", "天気は悪い。", ".eqb oig"),
    I("state", "市場は不安定だ。", ".mqf pie"),
    I("state", "空は明るい。", ".oqc oib"),
    I("state", "佐藤さんは強い。", ".bqc U4"),
    # ---- transitive
    I("transitive", "私はあなたを信頼する。", ".jaf U1 U2"),
    I("transitive", "田中さんは佐藤さんと協力する。", ".jaa U3 U4"),
    I("transitive", "動物は植物を食べる。", ".bad bid bie"),
    I("transitive", "私は計画を理解している。", ".cac U1 cid"),
    I("transitive", "あなたは理由を知っている。", ".cad U2 cif"),
    I("transitive", "私は利益を望む。", ".eac U1 eid"),
    I("transitive", "私は危険を恐れる。", ".ead U1 eic"),
    I("transitive", "田中さんは動物を好む。", ".eaa U3 bid"),
    I("transitive", "佐藤さんは危険を嫌う。", ".eab U4 eic"),
    I("transitive", "私は問題を解決する。", ".mah U1 mie", alts=[".mah> U1 mie"]),
    I("transitive", "私は道具を使う。", ".iad U1 iib"),
    I("transitive", "田中さんは資金を蓄積する。", ".pah U3 pih"),
    I("transitive", "私は予算を節約する。", ".pae U1 pid"),
    I("transitive", "私は新しい言語を学習する。", ".cae U1 dia:aqa"),
    I("transitive", "私は市場に投資する。", ".paf U1 pie"),
    # ---- question
    I("question", "あなたは疲れていますか。", "?bqf U2"),
    I("question", "あなたは理由を知っていますか。", "?cad U2 cif"),
    I("question", "田中さんは佐藤さんを信頼していますか。", "?jaf U3 U4"),
    I("question", "水は冷たいですか。", "?oqb oic"),
    I("question", "計画は成功しましたか。", "?maj< cid"),
    I("question", "あなたは危険を恐れていますか。", "?ead U2 eic"),
    I("question", "私に協力してくれますか。", "?jaa U2 U1"),
    I("question", "予算は十分ですか。", "?hqe pid"),
    I("question", "佐藤さんは動物が好きですか。", "?eaa U4 bid"),
    I("question", "あなたは何を考えていますか。", "?cab* U2", alts=["?cab U2"], tags=["wh"]), 
    I("question", "誰が計画を決定しましたか。", "?cag< _ cid", tags=["wh"]),
    # ---- command / request
    I("command", "私を信頼してください。", "!jaf U2 U1"),
    I("command", "問題を解決してください。", "!mah U2 mie"),
    I("command", "計画を説明してください。", "!dai U2 U1 cid"),
    I("command", "私に答えてください。", "!dac U2 U1"),
    I("command", "計画を覚えておいて。", "!caf U2 cid"),
    I("command", "水を節約してください。", "!pae U2 oic"),
    I("command", "田中さんを待ってください。", "!gaa U2 U3"),
    I("command", "危険を防いでください。", "!maf U2 eic"),
    I("command", "要求を承認してください。", "!nal U2 die"),
    I("command", "眠らないで。", "!-bae U2"),
    # ---- negation (whole clause and single slot)
    I("negation", "私は疲れていない。", ".-bqf U1"),
    I("negation", "水は冷たくない。", ".-oqb oic"),
    I("negation", "私は危険を恐れない。", ".-ead U1 eic"),
    I("negation", "田中さんは計画を知らない。", ".-cad U3 cid"),
    I("negation", "私はあなたを信頼しない。", ".-jaf U1 U2"),
    I("negation", "市場は安定していない。", ".-mqe pie", alts=[".mqf pie"]),
    I("negation", "予算は十分でない。", ".-hqe pid"),
    I("negation", "計画は成功しなかった。", ".-maj< cid"),
    I("negation", "私が信頼しているのは田中さんではない。", ".-2jaf U1 U3", tags=["slot_neg"]),
    I("negation", "私が好きなのは動物ではない。", ".-2eaa U1 bid", tags=["slot_neg"]),
    I("negation", "計画を決定したのは私ではない。", ".-1cag< U1 cid", alts=[".-1cag U1 cid"], tags=["slot_neg"]),
    # ---- tense / aspect
    I("tense", "私は計画を理解した。", ".cac< U1 cid"),
    I("tense", "田中さんは問題を解決するだろう。", ".mah> U3 mie"),
    I("tense", "私は今、計画を考えている。", ".cab* U1 cid"),
    I("tense", "田中さんはもう問題を解決してしまった。", ".mah^ U3 mie", alts=[".mah< U3 mie"]),
    I("tense", "私は佐藤さんを待っている。", ".gaa* U1 U4"),
    I("tense", "私は危険を恐れていた。", ".ead< U1 eic"),
    I("tense", "変化が起こるだろう。", ".mag> mic"),
    I("tense", "私はあなたに答えた。", ".dac< U1 U2"),
    I("tense", "佐藤さんは目標を決定している最中だ。", ".cag* U4 cic"),
    I("tense", "私は計画を学習し終えた。", ".cae^ U1 cid", alts=[".cae< U1 cid"]),
    # ---- embedded clauses (belief / speech)
    I("embed", "私は、田中さんが問題を解決したと信じている。", ".caa U1 {mah< U3 mie}"),
    I("embed", "私は、計画が重要だと考える。", ".cab U1 {cqe cid}", alts=[".caa U1 {cqe cid}"]),
    I("embed", "田中さんは、私が疲れていると言った。", ".dab< U3 _ {bqf U1}", alts=[".dab< U3 U1 {bqf U1}"]),
    I("embed", "私はあなたに、計画は成功したと言った。", ".dab< U1 U2 {maj< cid}"),
    I("embed", "佐藤さんは、水は冷たいと知っている。", ".cad U4 {oqb oic}"),
    I("embed", "私は、あなたが危険を恐れていると思う。", ".cab U1 {ead U2 eic}", alts=[".caa U1 {ead U2 eic}"]),
    I("embed", "私は、市場が不安定になると予測する。", ".cah U1 {mqf> pie}"),
    I("embed", "田中さんは私に、予算は十分だと通知した。", ".daf< U3 U1 {hqe pid}"),
    I("embed", "私はあなたに、問題を解決すると約束する。", ".dae U1 U2 {mah> U1 mie}"),
    I("embed", "私は、あなたが計画を理解していると信じている。", ".caa U1 {cac U2 cid}"),
    I("embed", "佐藤さんは田中さんに、水が必要かと尋ねた。", ".daa< U4 U3 {eqf oic}"),
    I("embed", "田中さんは私に、計画を説明すると約束した。", ".dae< U3 U1 {dai> U3 U1 cid}"),
    # ---- confidence
    I("confidence", "たぶん計画は成功するだろう。", ".maj> cid @6"),
    I("confidence", "田中さんはおそらく疲れている。", ".bqf U3 @6"),
    I("confidence", "水はきっと冷たい。", ".oqb oic @8"),
    I("confidence", "田中さんは計画を知っているかもしれない。", ".cad U3 cid @4"),
    I("confidence", "市場が安定する可能性はほとんどない。", ".mqe> pie @1", alts=[".mqe> pie @2"]),
    I("confidence", "計画が成功する確率は半々だ。", ".maj> cid @5"),
    I("confidence", "たぶん、あなたは危険を恐れている。", ".ead U2 eic @6"),
    I("confidence", "確実に予算は十分だ。", ".hqe pid @9", alts=[".hqe pid"]),
    # ---- hypothesis / implication
    I("hypothesis", "もし計画が成功すれば、利益は大きい。", "~lac {maj cid} {hqc eid}", alts=["~lac {maj> cid} {hqc eid}"]),
    I("hypothesis", "田中さんが問題を解決しなければ、予算が不足する。", "~lac {-mah U3 mie} {hqf pid}"),
    I("hypothesis", "もし水が冷たければ、私は疲れていない。", "~lac {oqb oic} {-bqf U1}"),
    I("hypothesis", "仮に市場が不安定なら、危険が増える。", "~lac {mqf pie} {hai eic}", alts=["~lac {mqf pie} {hai> eic}"]),
    I("hypothesis", "もし私が計画を決定すれば、あなたは満足するだろう。", "~lac {cag U1 cid} {eag> U2 cid}",
      alts=["~lac {cag> U1 cid} {eag> U2 cid}", "~lac {cag U1 cid} {eag U2 cid}"]),
    I("hypothesis", "もし価格が安ければ、私は買う。", "~lac {pqb pib} {paa U1}", alts=["~lac {pqb pib} {paa> U1}"]),
    # ---- numbers, units, time (gold must evaluate to True)
    I("numeric", "3足す4は7だ。", ".hab 7 3 4", eval=True),
    I("numeric", "5キロメートルは5000メートルと等しい。", ".lab 5'km 5000'm", eval=True),
    I("numeric", "10分は30秒より長い。", ".hac 10'min 30's", eval=True),
    I("numeric", "私は500円を払った。", ".pac< U1 500'jpy"),
    I("numeric", "私はあなたに1000円を支払う。", ".pac U1 1000'jpy U2", alts=[".pac> U1 1000'jpy U2"]),
    I("numeric", "2キログラムは500グラムより重い。", ".hac 2'kg 500'g", eval=True),
    I("numeric", "2026年11月20日は2026年11月21日より前だ。", ".gab &2026-11-20 &2026-11-21", eval=True),
    I("numeric", "数は増加している。", ".hai* hia"),
    I("numeric", "費用は減少した。", ".haj< pic"),
    I("numeric", "200円は80円より大きい。", ".hac 200'jpy 80'jpy", eval=True),
    # ---- response / reference (dialogue context given)
    I("response", "はい。", "=y", ctx=[("あなたは疲れていますか。", "?bqf U2")]),
    I("response", "いいえ。", "=n", ctx=[("あなたは疲れていますか。", "?bqf U2")]),
    I("response", "わかりません。", "=u", ctx=[("計画は成功しましたか。", "?maj< cid")]),
    I("response", "それで私は満足した。", ".mab %1 {eag< U1 mie}", ctx=[("田中さんは問題を解決した。", ".mah< U3 mie")], tags=["ref"]),
    I("response", "それが原因で、私は疲れている。", ".mab %1 {bqf U1}", ctx=[("水は冷たい。", ".oqb oic")], tags=["ref"]),
    I("response", "それが問題だ。", ".aba %1 mie", ctx=[("予算は不足している。", ".hqf pid")], tags=["ref"]),
]

TEST2 = [
    # ---- confidence
    I("confidence", "たぶん田中さんは規則を学習するだろう。", ".cae> U3 jid @6"),
    I("confidence", "きっと佐藤さんは疲れている。", ".bqf U4 @8"),
    I("confidence", "あなたは契約を理解しているかもしれない。", ".cac U2 jie @4"),
    I("confidence", "危険が減少する可能性はほとんどない。", ".haj> eic @1"),
    I("confidence", "田中さんが規則を決定する確率は半々だ。", ".cag> U3 jid @5"),
    I("confidence", "確実に私は契約を知っている。", ".cad U1 jie @9", alts=[".cad U1 jie"]),
    # ---- embed (発話・認知の内容節)
    I("embed", "佐藤さんは私に、規則は新しいと言った。", ".dab< U4 U1 {aqa jid}"),
    I("embed", "私は、田中さんが契約を承認したと思う。", ".cab U1 {nal< U3 jie}", alts=[".caa U1 {nal< U3 jie}"]),
    I("embed", "田中さんは、佐藤さんが問題を解決するだろうと予測している。", ".cah U3 {mah> U4 mie}"),
    I("embed", "私はあなたに、資金を節約すると約束した。", ".dae< U1 U2 {pae> U1 pih}"),
    I("embed", "あなたは、計画が重要だと知っている。", ".cad U2 {cqe cid}"),
    I("embed", "田中さんは私に、契約を説明したと通知した。", ".daf< U3 U1 {dai< U3 U1 jie}"),
    I("embed", "佐藤さんは、私が規則を学習していると信じている。", ".caa U4 {cae* U1 jid}"),
    I("embed", "私は佐藤さんに、問題が発生したと言った。", ".dab< U1 U4 {mag< mie}"),
    # ---- tense
    I("tense", "佐藤さんは契約を承認した。", ".nal< U4 jie"),
    I("tense", "私は田中さんを信頼するだろう。", ".jaf> U1 U3"),
    I("tense", "田中さんは今、私に規則を説明している。", ".dai* U3 U1 jid"),
    I("tense", "あなたはもう計画を決定してしまった。", ".cag^ U2 cid"),
    I("tense", "私は佐藤さんと協力していた。", ".jaa< U1 U4"),
    # ---- negation
    I("negation", "あなたが恐れているのは危険ではない。", ".-2ead U2 eic", tags=["slot_neg"]),
    I("negation", "田中さんは佐藤さんを信頼していなかった。", ".-jaf< U3 U4"),
    I("negation", "契約を承認したのは田中さんではない。", ".-1nal< U3 jie", alts=[".-1nal U3 jie"], tags=["slot_neg"]),
    I("negation", "計画は重要でない。", ".-cqe cid"),
    I("negation", "契約は有効でない。", ".-kqa jie", alts=[".kqb jie"]),
    # ---- hypothesis
    I("hypothesis", "もし佐藤さんが契約を承認すれば、私は満足する。", "~lac {nal U4 jie} {eag U1 jie}",
      alts=["~lac {nal> U4 jie} {eag> U1 jie}"]),
    I("hypothesis", "田中さんが規則を理解しなければ、問題が発生する。", "~lac {-cac U3 jid} {mag> mie}",
      alts=["~lac {-cac U3 jid} {mag mie}"]),
    I("hypothesis", "もし資金が十分なら、私は市場に投資する。", "~lac {hqe pih} {paf U1 pie}",
      alts=["~lac {hqe pih} {paf> U1 pie}"]),
    # ---- response (ref / yes-no)
    I("response", "そうです。", "=y", ctx=[("あなたは契約を知っていますか。", "?cad U2 jie")]),
    I("response", "違います。", "=n", ctx=[("田中さんは規則を学習しましたか。", "?cae< U3 jid")]),
    I("response", "それで田中さんは問題を理解した。", ".mab %1 {cac< U3 mie}",
      ctx=[("佐藤さんは問題を解決した。", ".mah< U4 mie")], tags=["ref"]),
    # ---- question / command
    I("question", "田中さんは何を決定しましたか。", "?cag< U3", tags=["wh"]),
    I("question", "誰が契約を承認しましたか。", "?nal< _ jie", tags=["wh"]),
    I("command", "規則を学習してください。", "!cae U2 jid"),
    I("command", "私に契約を説明してください。", "!dai U2 U1 jie"),
    I("command", "田中さんを信頼しないでください。", "!-jaf U2 U3"),
    # ---- numeric
    I("numeric", "4かける5は20だ。", ".hae 20 4 5", eval=True),
    I("numeric", "30分は1時間より短い。", ".haa 30'min 1'h", eval=True),
    I("numeric", "私は田中さんに2000円を支払うだろう。", ".pac> U1 2000'jpy U3"),
]

FEWSHOT = [
    I("state", "土は湿っている。", ".oqe oif"),
    I("transitive", "私は田中さんを信頼する。", ".jaf U1 U3"),
    I("question", "田中さんは健康ですか。", "?bqb U3"),
    I("command", "規則を説明してください。", "!dai U2 U1 jid"),
    I("negation", "田中さんは危険を知らない。", ".-cad U3 eic"),
    I("embed", "佐藤さんは、田中さんが疲れていると言った。", ".dab< U4 _ {bqf U3}"),
    I("confidence", "たぶん佐藤さんは契約を知っている。", ".cad U4 jie @6"),
    I("hypothesis", "もし規則が重要なら、私は規則を学習する。", "~lac {cqe jid} {cae U1 jid}"),
    I("numeric", "3キロメートルは3000メートルと等しい。", ".lab 3'km 3000'm", eval=True),
    I("response", "それで田中さんは満足した。", ".mab %1 {eag< U3 jie}",
      ctx=[("佐藤さんは契約を所有している。", ".jac U4 jie")], tags=["ref"]),
    I("state", "規則は古い。", ".aqb jid"),
    I("negation", "私が信頼しているのはあなたではない。", ".-2jaf U1 U2", tags=["slot_neg"]),
    I("tense", "田中さんは契約を所有していた。", ".jac< U3 jie"),
    I("transitive", "私は規則を学習する。", ".cae U1 jid"),
    I("transitive", "あなたは佐藤さんと競っている。", ".jab* U2 U4"),
    I("question", "誰が規則を決定しましたか。", "?cag< _ jid", tags=["wh"]),
    I("command", "怖がらないで。", "!-ead U2"),
    I("embed", "私は、規則が重要だと信じている。", ".caa U1 {cqe jid}"),
    I("numeric", "3時間は20分より長い。", ".hac 3'h 20'min", eval=True),
    I("response", "それが原因で、田中さんは疲れた。", ".mab %1 {bqf< U3}", ctx=[("佐藤さんは問題を解決した。", ".mah< U4 mie")], tags=["ref"]),
    I("transitive", "私はあなたに規則を説明する。", ".dai U1 U2 jid"),
    I("transitive", "私は古い規則を壊す。", ".iab U1 jid:aqb"),
    I("state", "光は明るい。", ".oqc oih"),
    # ---- confidence: 確信度の目安(@9 確実 / @8 きっと / @6 たぶん / @5 半々 / @4 かもしれない / @1 ほとんどない)
    I("confidence", "きっと田中さんは契約を知っている。", ".cad U3 jie @8"),
    I("confidence", "佐藤さんは疲れているかもしれない。", ".bqf U4 @4"),
    I("confidence", "危険が増える可能性はほとんどない。", ".hai> eic @1"),
    I("confidence", "計画が失敗する確率は半々だ。", ".mai> cid @5"),
    # ---- embed: 埋め込み節の内側にも時制を書く
    I("embed", "私は、佐藤さんが契約を理解したと信じている。", ".caa U1 {cac< U4 jie}"),
    I("embed", "私はあなたに、規則を説明すると約束する。", ".dae U1 U2 {dai> U1 U2 jid}"),
    I("embed", "佐藤さんは私に、契約は古いと通知した。", ".daf< U4 U1 {aqb jie}"),
    I("embed", "私は、田中さんが規則を学習していると思う。", ".cab U1 {cae* U3 jid}"),
    I("hypothesis", "もし田中さんが規則を決定すれば、私は満足するだろう。", "~lac {cag U3 jid} {eag> U1 jid}"),
    # ---- tense / negation: `-` は否定、過去は `<`
    I("negation", "田中さんは規則を学習しなかった。", ".-cae< U3 jid"),
    I("negation", "私は佐藤さんを待たなかった。", ".-gaa< U1 U4"),
    I("negation", "契約を所有しているのは佐藤さんではない。", ".-1jac U4 jie", tags=["slot_neg"]),
    I("tense", "佐藤さんは規則を学習している最中だ。", ".cae* U4 jid"),
    I("tense", "私はもう契約を承認してしまった。", ".nal^ U1 jie"),
    I("tense", "あなたは規則を理解するだろう。", ".cac> U2 jid"),
    # ---- numeric: 第1項が結果 / 金額は2番目
    I("numeric", "2足す5は7だ。", ".hab 7 2 5", eval=True),
    I("numeric", "10引く4は6だ。", ".had 6 10 4", eval=True),
    I("numeric", "私は田中さんに300円を支払った。", ".pac< U1 300'jpy U3"),
    I("numeric", "1時間は50分より長い。", ".hac 1'h 50'min", eval=True),
    I("numeric", "2026年11月22日は2026年11月20日より後だ。", ".gac &2026-11-22 &2026-11-20", eval=True),
    # ---- command: 第1項は常に聞き手 U2
    I("command", "契約を承認してください。", "!nal U2 jie"),
    I("command", "資金を節約してください。", "!pae U2 pih"),
    I("command", "問題を防いでください。", "!maf U2 mie"),
    # ---- question: 疑問詞は _、末尾の空項は書かない
    I("question", "佐藤さんは何を学習していますか。", "?cae* U4", tags=["wh"]),
    I("question", "誰が規則を知っていますか。", "?cad _ jid", tags=["wh"]),
    # ---- response / ref
    I("response", "それが規則だ。", ".aba %1 jid",
      ctx=[("田中さんは規則を決定した。", ".cag< U3 jid")], tags=["ref"]),
    # ---- 否定の焦点: 主語なら -1、目的語なら -2
    I("negation", "私が恐れているのは規則ではない。", ".-2ead U1 jid", tags=["slot_neg"]),
    I("negation", "田中さんが知っているのは契約ではない。", ".-2cad U3 jie", tags=["slot_neg"]),
    # ---- 「〜ていた」は否定ではなく過去
    I("tense", "あなたは契約を知っていた。", ".cad< U2 jie"),
    I("tense", "田中さんは規則を恐れていた。", ".ead< U3 jid"),
    I("tense", "佐藤さんは契約を望んでいた。", ".eac< U4 jie"),
    # ---- 埋め込み節の中の時制 / 修飾語の節
    I("embed", "私は、予算が十分になると予測する。", ".cah U1 {hqe> pid}"),
    I("embed", "田中さんは、契約が古くなると考えている。", ".cab U3 {aqb> jie}"),
    I("embed", "私は、規則は古いと知っている。", ".cad U1 {aqb jid}"),
    I("tense", "田中さんは契約を学習するだろう。", ".cae> U3 jie"),
]


def validate(items, prefix):
    out, seen = [], set()
    d = axl.Dictionary.load()
    for n, it in enumerate(items, 1):
        ctx = [{"ja": ja, "axl": a} for ja, a in it.get("ctx", [])]
        row = {"id": f"{prefix}{n:03d}", "category": it["category"], "tags": it.get("tags", []),
               "ja": it["ja"], "gold": it["gold"], "alts": it.get("alts", []), "ctx": ctx}
        if it.get("eval"):
            row["eval"] = True
        assert it["ja"] not in seen, f"duplicate sentence: {it['ja']}"
        seen.add(it["ja"])
        for line in [it["gold"]] + row["alts"]:
            doc = axl.Document(d)
            for c in ctx:
                doc.feed(c["axl"])
            r = doc.feed(line)
            if isinstance(r, axl.Clause):
                assert r.fmt() == line, f"{row['id']}: not canonical: {line} -> {r.fmt()}"
                issues = doc.type_issues(r)
                assert not issues, f"{row['id']}: type issues {issues}"
                if it.get("eval"):
                    assert doc.evaluate(r) is True, f"{row['id']}: does not evaluate to True: {line}"
            else:
                assert isinstance(r, axl.Response), f"{row['id']}: {line}"
        out.append(row)
    return out


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    test, shots = validate(TEST, "T"), validate(FEWSHOT, "F")
    test2 = validate(TEST2, "N")
    assert not {r["ja"] for r in test} & {r["ja"] for r in shots}, "test / few-shot sentence overlap"
    assert not {r["gold"] for r in test} & {r["gold"] for r in shots}, "test / few-shot gold overlap"
    resp = {"=y", "=n", "=u"}
    other_ja = {r["ja"] for r in test} | {r["ja"] for r in shots}
    other_gold = {r["gold"] for r in test} | {r["gold"] for r in shots}
    assert not {r["ja"] for r in test2} & other_ja, "testset2 sentence overlap"
    assert not ({r["gold"] for r in test2} - resp) & other_gold, "testset2 gold overlap"
    write(os.path.join(HERE, "testset.jsonl"), test)
    write(os.path.join(HERE, "fewshot.jsonl"), shots)
    write(os.path.join(HERE, "testset2.jsonl"), test2)
    from collections import Counter
    print(f"testset {len(test)} items, fewshot {len(shots)} items, testset2 {len(test2)} items")
    print(dict(Counter(r["category"] for r in test2)))