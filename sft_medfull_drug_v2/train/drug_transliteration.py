#!/usr/bin/env python3
"""Drug name transliteration v2 (办法5 INN词干 + 办法3 音节音译).

Fixes v1 failures:
1. Filter to DRUG terms only (exclude diseases/procedures pollution)
2. Strip ZH formulation suffixes (片/胶囊/注射液) before mining stems
3. Seeded INN stem list (verified against data, not blind mining)
4. Syllable-based prefix transliteration table (mined from data)

Pure CPU, no model. Usage:
    python sft_medfull_drug_v2/train/drug_transliteration.py
"""
import json
import re
from pathlib import Path
from collections import defaultdict, Counter

MERGED = Path("/workspace/Ranxd/datasets/terminologies/terms_merged.jsonl")
OUT_DIR = Path("/workspace/Ranxd/sft_medfull_drug_v2/results/transliteration")
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNSEEN_TEST = [
    ('futibatinib', '富替巴替尼'), ('sotorasib', '索托拉西布'), ('adagrasib', '阿达格拉西布'),
    ('capivasertib', '卡匹色替'), ('elacestrant', '艾拉司群'), ('tivozanib', '替沃扎尼'),
    ('infigratinib', '英菲格拉替尼'), ('enasidenib', '艾纳尼布'), ('niraparib', '尼拉帕利'),
    ('rucaparib', '卢卡帕利'), ('talazoparib', '他拉唑帕利'), ('ribociclib', '瑞波西利'),
    ('tisotumab vedotin', '替索单抗维多汀'), ('datopotamab deruxtecan', '达托泊单抗德鲁替康'),
    ('fam-trastuzumab deruxtecan', '德曲妥珠单抗'),
]

# 种子 INN 词干 (WHO 官方常见词干, 紧凑列表)
INN_STEMS = [
    'tinib', 'mab', 'zomib', 'parib', 'ciclib', 'serib', 'vir', 'cillin', 'mycin',
    'sartan', 'pril', 'olol', 'statin', 'gliptin', 'glutide', 'azole', 'caine',
    'profen', 'terol', 'lukast', 'nidazole', 'floxacin', 'ciclovir', 'conazole',
    'deruxtecan', 'vedotin', 'govitecan', 'soravtansine', 'cept', 'leukin', 'feron',
    'insulin', 'heparin', 'platin', 'mustine', 'trexate', 'asparaginase', 'alteplase',
    'estradiol', 'sone', 'solone', 'cortisone', 'prednisone', 'methasone', 'dipine',
    'azosin', 'triptan', 'coxib', 'setron', 'pride', 'azine', 'nib', 'sib', 'lisib',
    'rafenib', 'antib', 'pressin', 'tocin', 'relin', 'tropin', 'dil', 'tan', 'dronate',
    'bisphosphonate', 'captopril', 'mycin', 'cycline', 'penem', 'monobactam', 'fosbuvir',
    'asvir', 'previr', 'buvir', 'ciclovir', 'cysteine', 'gliflozin', 'gliptin', 'dutan',
    'mumab', 'zumab', 'cizumab', 'tuximab', 'limab', 'pladib', 'vastatin', 'prazole',
]

# 中文剂型后缀 (挖词干前先剥离)
ZH_FORMS = ['注射用', '注射液', '注射剂', '胶囊', '颗粒', '口服液', '口服溶液', '滴丸', '滴眼液',
            '滴鼻液', '滴耳液', '喷雾剂', '气雾剂', '吸入剂', '软膏', '乳膏', '凝胶', '贴剂', '贴片',
            '栓', '散', '丸', '膏', '糖浆', '合剂', '酊', '搽剂', '洗剂', '膜', '粉针', '冻干',
            '缓释片', '缓释胶囊', '控释片', '分散片', '咀嚼片', '含片', '泡腾片', '肠溶片', '肠溶胶囊',
            '片', '溶液', '乳', '露', '酏']

# 药物中文特征 (用于过滤非药物术语)
ZH_DRUG_CHARS = ['替尼', '单抗', '西林', '霉素', '沙星', '普利', '地平', '洛尔', '他汀', '列汀',
                 '鲁肽', '康唑', '卡因', '洛芬', '特罗', '司琼', '必利', '嗪', '坦', '铂', '松', '龙',
                 '胰岛素', '肝素', '干扰素', '介素', '疫苗', '注射液', '胶囊', '片', '颗粒', '口服']


def is_drug_term(en, zh, origin, src_file):
    """Filter to drug terms only (exclude diseases/procedures/chemicals pollution)."""
    # Strong signals: from drug-focused sources
    if origin == 'new_drug':
        return True
    if any(x in (src_file or '').lower() for x in ['drug', 'pi_drug', 'nmpa', 'pharmac']):
        return True
    # ZH has drug characteristics
    if any(c in zh for c in ZH_DRUG_CHARS):
        return True
    # EN single word ending in known INN stem
    en_clean = en.split()[0] if en else ''
    if re.match(r'^[a-z]+$', en_clean) and any(en_clean.endswith(s) for s in INN_STEMS):
        return True
    return False


def strip_zh_form(zh):
    """Strip Chinese formulation suffix to get base drug name."""
    for form in sorted(ZH_FORMS, key=len, reverse=True):
        if zh.endswith(form) and len(zh) > len(form):
            return zh[:-len(form)]
    return zh


def load_drug_pairs():
    """Load DRUG-only EN->ZH pairs, with ZH formulation stripped."""
    pairs = []
    with MERGED.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            en = (d.get('source_term') or '').strip().lower()
            zh = (d.get('target_term') or '').strip()
            origin = d.get('merge_origin', '')
            src = d.get('source_file', '')
            if not en or not zh:
                continue
            if not is_drug_term(en, zh, origin, src):
                continue
            # Only single-token or two-token EN names (skip long phrases)
            if len(en.split()) > 3:
                continue
            zh_base = strip_zh_form(zh)
            if zh_base and len(zh_base) >= 2:
                pairs.append((en, zh_base, zh))
    return pairs


def mine_stem_rules(pairs, min_count=3):
    """Mine INN stem -> ZH suffix rules using seeded stems (verified against data)."""
    rules = {}
    for stem in INN_STEMS:
        # Find drugs whose first token ends with this stem
        members = []
        for en, zh_base, zh_full in pairs:
            en_parts = en.replace('-', ' ').split()
            if not en_parts:
                continue
            en_first = en_parts[0]
            if en_first.endswith(stem) and len(en_first) > len(stem):
                members.append((en_first, zh_base))
        if len(members) < min_count:
            continue
        # Find consistent ZH suffix (try lengths 1-4)
        zh_suf_count = Counter()
        for en_first, zh_base in members:
            for zl in range(1, 5):
                if len(zh_base) >= zl:
                    zh_suf_count[zh_base[-zl:]] += 1
        if not zh_suf_count:
            continue
        # Pick the longest ZH suffix with high confidence
        best = None
        for zl in range(4, 0, -1):
            cands = [(s, c) for s, c in zh_suf_count.items() if len(s) == zl]
            if cands:
                s, c = max(cands, key=lambda x: x[1])
                conf = c / len(members)
                if conf >= 0.6:
                    best = (s, c, conf)
                    break
        if best:
            zh_suf, cnt, conf = best
            rules[stem] = {
                'zh_suffix': zh_suf, 'count': len(members),
                'confidence': round(conf, 3),
                'examples': [(e, z) for e, z in members[:4]],
            }
    return rules


def split_syllables(word):
    """Split English word into rough syllables (vowel-group heuristic)."""
    word = word.lower()
    syllables = []
    cur = ''
    vowels = 'aeiouy'
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel:
            cur += ch
            prev_vowel = True
        else:
            if prev_vowel and cur:
                # Consonant after vowel: syllable may end here
                syllables.append(cur)
                cur = ch
                prev_vowel = False
            else:
                cur += ch
    if cur:
        syllables.append(cur)
    # Merge very short fragments
    merged = []
    for s in syllables:
        if merged and len(s) <= 1 and not any(v in s for v in vowels):
            merged[-1] += s
        else:
            merged.append(s)
    return merged


def build_syllable_table(pairs, stem_rules):
    """Mine EN syllable -> ZH char mapping from (prefix_en, prefix_zh) pairs."""
    syl2zh = defaultdict(Counter)
    for en, zh_base, _ in pairs:
        en_parts = en.replace('-', ' ').split()
        if not en_parts:
            continue
        en_first = en_parts[0]
        # Find stem and strip it
        matched = None
        for stem in sorted(stem_rules.keys(), key=len, reverse=True):
            if en_first.endswith(stem) and len(en_first) > len(stem):
                matched = stem
                break
        if not matched:
            continue
        prefix_en = en_first[:-len(matched)]
        zh_suf = stem_rules[matched]['zh_suffix']
        if not zh_base.endswith(zh_suf):
            continue
        prefix_zh = zh_base[:-len(zh_suf)]
        if not prefix_en or not prefix_zh:
            continue
        syls = split_syllables(prefix_en)
        # Align syllables to ZH chars (only when counts match, for clean signal)
        if len(syls) == len(prefix_zh):
            for s, z in zip(syls, prefix_zh):
                syl2zh[s][z] += 1
    # Build final table: syllable -> most common char
    table = {s: dict(c.most_common(5)) for s, c in syl2zh.items() if sum(c.values()) >= 2}
    return table, syl2zh


def transliterate_prefix(prefix_en, syl_table, syl2zh):
    """Transliterate EN prefix to ZH using syllable table."""
    if not prefix_en:
        return '', []
    syls = split_syllables(prefix_en)
    result = []
    detail = []
    for s in syls:
        if s in syl_table:
            best_char = max(syl_table[s].items(), key=lambda x: x[1])[0]
            result.append(best_char)
            detail.append((s, best_char, dict(list(syl_table[s].items())[:3])))
        else:
            # Try fuzzy: find similar syllable in table
            best_match, best_score = None, 0
            for ts in syl_table:
                score = sum(1 for a, b in zip(s, ts) if a == b) / max(len(s), len(ts))
                if score > best_score:
                    best_score, best_match = score, ts
            if best_match and best_score >= 0.6:
                best_char = max(syl_table[best_match].items(), key=lambda x: x[1])[0]
                result.append(best_char)
                detail.append((s, best_char, {'fuzzy': best_match, 'score': round(best_score, 2)}))
            else:
                result.append('?')
                detail.append((s, '?', {'note': 'no mapping'}))
    return ''.join(result), detail


def translate_novel_drug(drug_en, stem_rules, syl_table, syl2zh):
    """Translate novel drug: stem suffix + syllable-transliterated prefix."""
    drug_clean = drug_en.lower().strip()
    words = drug_clean.replace('-', ' ').replace('fam ', '').split()
    parts = []
    details = []
    for word in words:
        matched = None
        for stem in sorted(stem_rules.keys(), key=len, reverse=True):
            if word.endswith(stem) and len(word) > len(stem):
                matched = stem
                break
        if matched:
            zh_suf = stem_rules[matched]['zh_suffix']
            prefix_en = word[:-len(matched)]
            prefix_zh, syl_detail = transliterate_prefix(prefix_en, syl_table, syl2zh)
            if prefix_zh and '?' not in prefix_zh:
                parts.append(prefix_zh + zh_suf)
                details.append({'word': word, 'stem': matched, 'zh_suffix': zh_suf,
                                'prefix_en': prefix_en, 'prefix_zh': prefix_zh, 'syls': syl_detail})
            else:
                parts.append((prefix_zh or '') + zh_suf)
                details.append({'word': word, 'stem': matched, 'zh_suffix': zh_suf,
                                'prefix_en': prefix_en, 'prefix_zh': prefix_zh, 'syls': syl_detail,
                                'note': 'prefix has unknown syllables'})
        else:
            prefix_zh, syl_detail = transliterate_prefix(word, syl_table, syl2zh)
            parts.append(prefix_zh or word)
            details.append({'word': word, 'stem': None, 'prefix_zh': prefix_zh, 'syls': syl_detail})
    return ''.join(parts), details


def main():
    print("=" * 80)
    print("药名音译系统 v2 (办法5 INN词干 + 办法3 音节音译)")
    print("=" * 80)

    print("\n[1/5] 加载并过滤药物对...")
    pairs = load_drug_pairs()
    print(f"  药物对: {len(pairs):,} 条 (已过滤非药物, 已剥离中文剂型)")

    print("\n[2/5] 挖掘 INN 词干规则 (种子验证)...")
    stem_rules = mine_stem_rules(pairs)
    print(f"  验证出 {len(stem_rules)} 条词干规则")
    top = sorted(stem_rules.items(), key=lambda kv: -kv[1]['count'])[:25]
    for stem, info in top:
        print(f"    -{stem:<14} → {info['zh_suffix']:<5} (n={info['count']}, conf={info['confidence']})")
    with (OUT_DIR / 'stem_rules.json').open('w', encoding='utf-8') as f:
        json.dump(stem_rules, f, ensure_ascii=False, indent=2)

    print("\n[3/5] 建音节音译表...")
    syl_table, syl2zh = build_syllable_table(pairs, stem_rules)
    print(f"  音节表: {len(syl_table):,} 个音节有映射")
    sample_syls = list(syl_table.items())[:10]
    for s, chars in sample_syls:
        print(f"    {s:<8} → {chars}")
    with (OUT_DIR / 'syllable_table.json').open('w', encoding='utf-8') as f:
        json.dump(syl_table, f, ensure_ascii=False, indent=2)

    print("\n[4/5] 测试 15 个未收录药名...")
    print(f"\n{'英文药名':<28}{'标准译名':<14}{'系统生成':<16}{'判定'}")
    print("-" * 80)
    results = []
    correct = partial = wrong = 0
    for en, std in UNSEEN_TEST:
        gen, details = translate_novel_drug(en, stem_rules, syl_table, syl2zh)
        if gen == std:
            verdict = '✅完全对'; correct += 1
        elif std in gen or gen in std:
            verdict = '🔶部分'; partial += 1
        elif len(set(gen) & set(std)) >= max(1, len(std)//2):
            verdict = '🔶近似'; partial += 1
        else:
            verdict = '❌错'; wrong += 1
        print(f"{en:<28}{std:<14}{gen:<16}{verdict}")
        results.append({'en': en, 'standard': std, 'generated': gen, 'verdict': verdict, 'details': details})

    print("-" * 80)
    print(f"\n统计: 完全对 {correct}/15, 部分/近似 {partial}/15, 错 {wrong}/15")
    print(f"完全正确率: {correct/15*100:.0f}%, 可用率: {(correct+partial)/15*100:.0f}%")

    print("\n[5/5] 保存报告...")
    report = {
        'drug_pairs': len(pairs), 'stem_rules_count': len(stem_rules),
        'syllable_table_size': len(syl_table), 'test_results': results,
        'summary': {'correct': correct, 'partial': partial, 'wrong': wrong, 'total': 15},
    }
    with (OUT_DIR / 'novel_drug_report.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  报告: {OUT_DIR/'novel_drug_report.json'}")
    print(f"  词干规则: {OUT_DIR/'stem_rules.json'}")
    print(f"  音节表: {OUT_DIR/'syllable_table.json'}")
    print("=" * 80)


if __name__ == '__main__':
    main()
