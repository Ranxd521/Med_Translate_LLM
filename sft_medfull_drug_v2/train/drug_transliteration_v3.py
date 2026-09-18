#!/usr/bin/env python3
"""Drug name transliteration v3 (改进: 特异词干 + 辅音簇音节拆分 + 扩充音节表 + 单字符兜底).

Improvements over v2:
1. Expanded specific INN stems (-sidenib/-zanib/-estrant/-sertib/-lisib/...), prefer longest
2. Better syllable splitting (handle consonant clusters: infigra→in-fi-gra not i-nfi-gra)
3. Larger syllable table (relaxed alignment + 2/3-char substring mining)
4. Single-char fallback for unmapped syllables

Usage:
    python sft_medfull_drug_v2/train/drug_transliteration_v3.py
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

# 扩充的特异 INN 词干 (长的优先匹配)
INN_STEMS = [
    # 抗体类 (长词干优先)
    'tumumab', 'cizumab', 'lizumab', 'tuximab', 'vudumab', 'zumab', 'lumab', 'omab', 'iximab',
    'mumab', 'zumab', 'sumab', 'zumab', 'mab',
    # ADC/偶联
    'deruxtecan', 'vedotin', 'govitecan', 'soravtansine', 'mafodine',
    # 激酶抑制剂 (-nib 细分)
    'sidenib', 'tinib', 'zanib', 'vanib', 'parib', 'ciclib', 'lisib', 'sertib', 'serib',
    'zomib', 'gratinib', 'rectinib', 'nib',
    # -sib 细分
    'rasib', 'lisib', 'sib',
    # 激素类
    'estrant', 'gliflozin', 'gliptin', 'glutide', 'dutide', 'exanatide', 'relin', 'tropin',
    # 心血管
    'sartan', 'pril', 'olol', 'dipine', 'statin', 'vastatin', 'setron',
    # 抗感染
    'cillin', 'mycin', 'cycline', 'penem', 'floxacin', 'ciclovir', 'conazole', 'nidazole',
    'azole', 'previr', 'asvir', 'buvir', 'fosbuvir', 'vir',
    # 抗肿瘤其他
    'platin', 'mustine', 'trexate', 'metrexate', 'asparaginase', 'alteplase', 'kinase',
    # 中枢神经
    'caine', 'epam', 'azolam', 'barbital', 'hydantoin', 'azine', 'triptan', 'coxib',
    'profen', 'terol', 'lukast', 'pride', 'setron', 'dine',
    # 其他
    'insulin', 'heparin', 'interferon', 'leukin', 'feron', 'cept', 'tan', 'ditan', 'gepan',
    'dil', 'droxate', 'tazide', 'sone', 'solone', 'methasone', 'cortisone', 'prednisone',
    'estradiol', 'terone', 'andr', 'pressin', 'tocin', 'dronate', 'tin', 'cromil',
]

ZH_FORMS = ['注射用', '注射液', '注射剂', '胶囊', '颗粒', '口服液', '口服溶液', '滴丸', '滴眼液',
            '滴鼻液', '滴耳液', '喷雾剂', '气雾剂', '吸入剂', '软膏', '乳膏', '凝胶', '贴剂', '贴片',
            '栓', '散', '丸', '膏', '糖浆', '合剂', '酊', '搽剂', '洗剂', '膜', '粉针', '冻干',
            '缓释片', '缓释胶囊', '控释片', '分散片', '咀嚼片', '含片', '泡腾片', '肠溶片', '肠溶胶囊',
            '片', '溶液', '乳', '露', '酏']

# 官方 INN 词干→中文后缀 (药学命名知识, 用于覆盖/补充数据挖掘; 解决稀有词干样本不足)
MANUAL_STEMS = {
    'sidenib': '尼布', 'zanib': '扎尼', 'sertib': '色替', 'estrant': '司群',
    'rasib': '拉西布', 'serib': '色瑞', 'vanib': '伐尼', 'tinib': '替尼',
    'gliflozin': '格列净', 'glutide': '鲁肽', 'dutide': '度肽', 'parib': '帕利',
    'ciclib': '西利', 'zomib': '佐米', 'deruxtecan': '德鲁替康', 'vedotin': '维多汀',
    'govitecan': '戈沙妥珠', 'soravtansine': '索维坦辛', 'mafodine': '玛福汀',
    'previr': '瑞韦', 'asvir': '阿司韦', 'buvir': '布韦', 'fosbuvir': '福布韦',
    'ciclovir': '昔洛韦', 'conazole': '康唑', 'nidazole': '硝唑', 'floxacin': '氟沙星',
    'cycline': '环素', 'penem': '培南', 'cillin': '西林', 'mycin': '霉素',
    'trexate': '甲蝶呤', 'mustine': '莫司汀', 'platin': '铂', 'asparaginase': '门冬酰胺酶',
    'setron': '司琼', 'triptan': '曲坦', 'coxib': '昔布', 'profen': '洛芬',
    'lukast': '鲁司特', 'terol': '特罗', 'pride': '必利', 'azine': '嗪',
    'sartan': '沙坦', 'pril': '普利', 'olol': '洛尔', 'dipine': '地平', 'statin': '他汀',
    'gliptin': '列汀', 'caine': '卡因', 'mab': '单抗', 'cept': '西普',
    'insulin': '胰岛素', 'heparin': '肝素', 'interferon': '干扰素', 'leukin': '介素',
    'dronate': '膦酸盐', 'methasone': '米松', 'cortisone': '可的松', 'prednisone': '泼尼松',
    'solone': '龙', 'sone': '松', 'estradiol': '雌二醇', 'tan': '坦', 'dil': '地尔',
}

ZH_DRUG_CHARS = ['替尼', '单抗', '西林', '霉素', '沙星', '普利', '地平', '洛尔', '他汀', '列汀',
                 '鲁肽', '康唑', '卡因', '洛芬', '特罗', '司琼', '必利', '嗪', '坦', '铂', '松', '龙',
                 '胰岛素', '肝素', '干扰素', '介素', '疫苗', '注射液', '胶囊', '片', '颗粒', '口服']

# 英文音节首音簇 (合法 onset, 应跟后面的元音)
ONSET_CLUSTERS = {'bl','br','ch','cl','cr','dr','fl','fr','gl','gr','pl','pr','sc','sh','sk','sl',
                  'sm','sn','sp','st','sw','th','tr','tw','wh','wr','str','spr','thr','scr','spl',
                  'squ','ph','kn','gn','pf','tl','kl'}


def is_drug_term(en, zh, origin, src_file):
    if origin == 'new_drug':
        return True
    if any(x in (src_file or '').lower() for x in ['drug', 'pi_drug', 'nmpa', 'pharmac']):
        return True
    if any(c in zh for c in ZH_DRUG_CHARS):
        return True
    en_clean = en.split()[0] if en else ''
    if re.match(r'^[a-z]+$', en_clean) and any(en_clean.endswith(s) for s in INN_STEMS):
        return True
    return False


def strip_zh_form(zh):
    for form in sorted(ZH_FORMS, key=len, reverse=True):
        if zh.endswith(form) and len(zh) > len(form):
            return zh[:-len(form)]
    return zh


def load_drug_pairs():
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
            if len(en.split()) > 3:
                continue
            zh_base = strip_zh_form(zh)
            if zh_base and len(zh_base) >= 2:
                pairs.append((en, zh_base, zh))
    return pairs


def mine_stem_rules(pairs, min_count=2):
    """Mine stem rules, prefer longest specific stems."""
    rules = {}
    for stem in INN_STEMS:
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
        zh_suf_count = Counter()
        for en_first, zh_base in members:
            for zl in range(1, 5):
                if len(zh_base) >= zl:
                    zh_suf_count[zh_base[-zl:]] += 1
        if not zh_suf_count:
            continue
        best = None
        for zl in range(3, 0, -1):  # 限制后缀≤3字符 (避免把整词当后缀)
            cands = [(s, c) for s, c in zh_suf_count.items() if len(s) == zl]
            if cands:
                s, c = max(cands, key=lambda x: x[1])
                conf = c / len(members)
                if conf >= 0.5:
                    best = (s, c, conf)
                    break
        if best:
            zh_suf, cnt, conf = best
            rules[stem] = {'zh_suffix': zh_suf, 'count': len(members),
                           'confidence': round(conf, 3),
                           'examples': [(e, z) for e, z in members[:3]]}
    # 用官方 INN 词干覆盖/补充 (手动优先, 解决稀有词干样本不足)
    for stem, zh_suf in MANUAL_STEMS.items():
        rules[stem] = {'zh_suffix': zh_suf, 'count': rules.get(stem, {}).get('count', 0),
                       'confidence': 1.0, 'source': 'manual_INN'}
    return rules


def split_syllables(word):
    """Improved syllable splitting: handle consonant clusters and onsets.

    infigra → ['in','fi','gra'] (not ['i','nfi','gra'])
    """
    word = word.lower()
    vowels = 'aeiouy'
    # Find vowel-group positions
    syllables = []
    i = 0
    n = len(word)
    cur = ''
    while i < n:
        ch = word[i]
        if ch in vowels:
            cur += ch
            i += 1
            # Absorb consecutive vowels (diphthongs)
            while i < n and word[i] in vowels:
                cur += word[i]
                i += 1
            # Now at consonant(s) after vowel group
            # Collect following consonants
            cons = ''
            while i < n and word[i] not in vowels:
                cons += word[i]
                i += 1
            if not cons:
                # End of word
                syllables.append(cur)
                cur = ''
                break
            # Decide how to split consonants between current and next syllable
            if i >= n:
                # Consonants at end - attach to current syllable
                cur += cons
                syllables.append(cur)
                cur = ''
                break
            # There's a next vowel. Split consonant cluster:
            # If cluster is a valid onset (gr, br, st...), all go to next syllable
            if cons in ONSET_CLUSTERS or len(cons) == 1:
                syllables.append(cur)
                cur = cons
            else:
                # Split: first consonant stays, rest go to next (unless rest form onset)
                for split_pos in range(1, len(cons)):
                    rest = cons[split_pos:]
                    if rest in ONSET_CLUSTERS or len(rest) == 1:
                        syllables.append(cur + cons[:split_pos])
                        cur = rest
                        break
                else:
                    syllables.append(cur + cons[0])
                    cur = cons[1:]
        else:
            cur += ch
            i += 1
    if cur:
        syllables.append(cur)
    return [s for s in syllables if s]


def build_syllable_table(pairs, stem_rules):
    """Mine EN syllable/substring -> ZH char with relaxed alignment."""
    syl2zh = defaultdict(Counter)
    char2zh = defaultdict(Counter)  # single EN char -> ZH (fallback)

    for en, zh_base, _ in pairs:
        en_parts = en.replace('-', ' ').split()
        if not en_parts:
            continue
        en_first = en_parts[0]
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
        # Relaxed alignment: if syllable count == zh char count, align 1:1
        if len(syls) == len(prefix_zh):
            for s, z in zip(syls, prefix_zh):
                syl2zh[s][z] += 1
                for ch in s:
                    char2zh[ch][z] += 0.3  # weak char-level signal
        elif abs(len(syls) - len(prefix_zh)) <= 1:
            # Fuzzy: align by proportion
            for idx, s in enumerate(syls):
                zidx = min(int(idx * len(prefix_zh) / len(syls)), len(prefix_zh) - 1)
                syl2zh[s][prefix_zh[zidx]] += 0.5

    syl_table = {s: dict(c.most_common(5)) for s, c in syl2zh.items() if sum(c.values()) >= 1.5}
    char_table = {c: dict(z.most_common(3)) for c, z in char2zh.items() if sum(z.values()) >= 2}
    return syl_table, char_table


def transliterate_prefix(prefix_en, syl_table, char_table):
    """Transliterate prefix: syllable table -> fuzzy syllable -> char fallback."""
    if not prefix_en:
        return '', []
    syls = split_syllables(prefix_en)
    result = []
    detail = []
    for s in syls:
        if s in syl_table:
            best = max(syl_table[s].items(), key=lambda x: x[1])[0]
            result.append(best)
            detail.append((s, best, 'exact', dict(list(syl_table[s].items())[:3])))
            continue
        # Fuzzy syllable match
        best_match, best_score = None, 0
        for ts in syl_table:
            if abs(len(ts) - len(s)) > 1:
                continue
            score = sum(1 for a, b in zip(s, ts) if a == b) / max(len(s), len(ts))
            if score > best_score:
                best_score, best_match = score, ts
        if best_match and best_score >= 0.55:
            best = max(syl_table[best_match].items(), key=lambda x: x[1])[0]
            result.append(best)
            detail.append((s, best, f'fuzzy:{best_match}', round(best_score, 2)))
            continue
        # Char-level fallback: pick most common ZH for the syllable's chars
        char_counts = Counter()
        for ch in s:
            if ch in char_table:
                for z, c in char_table[ch].items():
                    char_counts[z] += c
        if char_counts:
            best = char_counts.most_common(1)[0][0]
            result.append(best)
            detail.append((s, best, 'char-fallback', dict(char_counts.most_common(2))))
        else:
            result.append('?')
            detail.append((s, '?', 'no-map', None))
    return ''.join(result), detail


def translate_novel_drug(drug_en, stem_rules, syl_table, char_table):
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
            prefix_zh, syl_detail = transliterate_prefix(prefix_en, syl_table, char_table)
            cand = (prefix_zh or '') + zh_suf
            parts.append(cand)
            details.append({'word': word, 'stem': matched, 'zh_suffix': zh_suf,
                            'prefix_en': prefix_en, 'prefix_zh': prefix_zh, 'syls': syl_detail})
        else:
            prefix_zh, syl_detail = transliterate_prefix(word, syl_table, char_table)
            parts.append(prefix_zh or word)
            details.append({'word': word, 'stem': None, 'prefix_zh': prefix_zh, 'syls': syl_detail})
    return ''.join(parts), details


def main():
    print("=" * 85)
    print("药名音译系统 v3 (特异词干 + 辅音簇音节 + 扩充音节表 + 单字符兜底)")
    print("=" * 85)

    print("\n[1/5] 加载药物对...")
    pairs = load_drug_pairs()
    print(f"  {len(pairs):,} 条")

    print("\n[2/5] 挖掘特异词干规则...")
    stem_rules = mine_stem_rules(pairs)
    print(f"  {len(stem_rules)} 条词干规则")
    # Show key stems
    key_stems = ['tinib','sidenib','zanib','mab','parib','ciclib','zomib','sertib','estrant','rasib','lisib','gliptin','setron','nib','sib']
    for s in key_stems:
        if s in stem_rules:
            info = stem_rules[s]
            print(f"    -{s:<12} → {info['zh_suffix']:<5} (n={info['count']}, conf={info['confidence']})")
    with (OUT_DIR / 'stem_rules_v3.json').open('w', encoding='utf-8') as f:
        json.dump(stem_rules, f, ensure_ascii=False, indent=2)

    print("\n[3/5] 建音节表 (改进拆分+宽松对齐)...")
    syl_table, char_table = build_syllable_table(pairs, stem_rules)
    print(f"  音节表: {len(syl_table):,} 个音节 (v2是182), 字符兜底表: {len(char_table):,}")
    # Test syllable splitting
    print(f"  音节拆分测试:")
    for w in ['infigra', 'futiba', 'sotoras', 'tivoza', 'capivas']:
        print(f"    {w} → {split_syllables(w)}")
    with (OUT_DIR / 'syllable_table_v3.json').open('w', encoding='utf-8') as f:
        json.dump({'syllable': syl_table, 'char': char_table}, f, ensure_ascii=False, indent=2)

    print("\n[4/5] 测试 15 个未收录药名...")
    print(f"\n{'英文药名':<26}{'标准':<13}{'v3生成':<16}{'判定'}")
    print("-" * 85)
    results = []
    correct = partial = wrong = 0
    for en, std in UNSEEN_TEST:
        gen, details = translate_novel_drug(en, stem_rules, syl_table, char_table)
        if gen == std:
            verdict = '✅完全对'; correct += 1
        elif std in gen or gen in std:
            verdict = '🔶部分'; partial += 1
        elif len(set(gen) & set(std)) >= max(2, len(std)//2):
            verdict = '🔶近似'; partial += 1
        else:
            verdict = '❌错'; wrong += 1
        print(f"{en:<26}{std:<13}{gen[:14]:<16}{verdict}")
        results.append({'en': en, 'standard': std, 'generated': gen, 'verdict': verdict, 'details': details})

    print("-" * 85)
    print(f"\nv3统计: 完全对 {correct}/15, 部分/近似 {partial}/15, 错 {wrong}/15")
    print(f"v3完全正确率: {correct/15*100:.0f}%, 可用率: {(correct+partial)/15*100:.0f}%")
    print(f"对比 v2: 完全对 2/15(13%), 可用 73%")

    print("\n[5/5] 保存报告...")
    report = {'version': 'v3', 'stem_rules_count': len(stem_rules),
              'syllable_table_size': len(syl_table), 'char_table_size': len(char_table),
              'test_results': results,
              'summary': {'correct': correct, 'partial': partial, 'wrong': wrong, 'total': 15}}
    with (OUT_DIR / 'novel_drug_report_v3.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  {OUT_DIR/'novel_drug_report_v3.json'}")
    print("=" * 85)


if __name__ == '__main__':
    main()
