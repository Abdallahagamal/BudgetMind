"""Source registry + fetch adapters for Sprint 4.

COLLECTION-SIDE ONLY. This module knows source names; training code never imports it.
Every adapter returns a list of {"text": str, "meta": {...}} candidates for ONE source.
"""
from __future__ import annotations
import io, json, re, tarfile, urllib.request
from dataclasses import dataclass, field
from typing import Callable

import hf_client as H
import native
import wrappers as W
from util import clean, html_to_text, mcq, nwords, rng_for, is_english_like

# TYPE labels (taxonomy v2.1, Section 2.1)
FACT, TRANS, SUMM, CODE, MATH, ANAL, ARCH, CREA = (
    "Factual Q&A", "Translation", "Summarization", "Coding & Debugging",
    "Mathematical Reasoning", "Analytical/Logical Reasoning", "Architecture & System Design",
    "Creative & Open-Ended Generation")

LANG = {  # wmt24pp locale / Tatoeba ISO-639-3 -> English name
    "ar_EG": "Arabic", "bg_BG": "Bulgarian", "bn_IN": "Bengali", "ca_ES": "Catalan", "cs_CZ": "Czech", "da_DK": "Danish",
    "de_DE": "German", "el_GR": "Greek", "es_MX": "Spanish", "et_EE": "Estonian", "fa_IR": "Persian", "fi_FI": "Finnish",
    "fr_FR": "French", "he_IL": "Hebrew", "hi_IN": "Hindi", "hr_HR": "Croatian", "hu_HU": "Hungarian", "id_ID": "Indonesian",
    "it_IT": "Italian", "ja_JP": "Japanese", "ko_KR": "Korean", "lt_LT": "Lithuanian", "lv_LV": "Latvian", "nl_NL": "Dutch",
    "pl_PL": "Polish", "pt_BR": "Portuguese", "ro_RO": "Romanian", "ru_RU": "Russian", "sk_SK": "Slovak", "sv_SE": "Swedish",
    "th_TH": "Thai", "tr_TR": "Turkish", "uk_UA": "Ukrainian", "vi_VN": "Vietnamese", "zh_CN": "Chinese",
}
ISO3 = {
    "fra": "French", "deu": "German", "spa": "Spanish", "ita": "Italian", "por": "Portuguese", "rus": "Russian", "jpn": "Japanese",
    "cmn": "Chinese", "tur": "Turkish", "ara": "Arabic", "nld": "Dutch", "pol": "Polish", "swe": "Swedish", "fin": "Finnish",
    "heb": "Hebrew", "hun": "Hungarian", "ukr": "Ukrainian", "ces": "Czech", "ell": "Greek", "dan": "Danish", "kor": "Korean",
    "vie": "Vietnamese", "ind": "Indonesian", "hin": "Hindi", "ron": "Romanian", "bul": "Bulgarian", "cat": "Catalan",
}
FLORES = {"fra_Latn": "French", "deu_Latn": "German", "spa_Latn": "Spanish", "ita_Latn": "Italian", "por_Latn": "Portuguese",
          "rus_Cyrl": "Russian", "jpn_Jpan": "Japanese", "zho_Hans": "Chinese", "tur_Latn": "Turkish", "arb_Arab": "Arabic",
          "nld_Latn": "Dutch", "pol_Latn": "Polish", "swe_Latn": "Swedish", "fin_Latn": "Finnish", "heb_Hebr": "Hebrew",
          "hun_Latn": "Hungarian", "ukr_Cyrl": "Ukrainian", "ces_Latn": "Czech", "ell_Grek": "Greek", "kor_Hang": "Korean",
          "vie_Latn": "Vietnamese", "ind_Latn": "Indonesian", "hin_Deva": "Hindi", "ron_Latn": "Romanian", "ben_Beng": "Bengali"}


@dataclass
class Src:
    sid: str
    label: str
    role: str                 # "train" | "test"
    origin: str               # real-native | real-wrapped | real-curated | synthetic-origin
    hf: str                   # canonical location
    license: str
    license_evidence: str
    fetch: Callable[[], list[dict]]
    quota: int                # rows wanted in the final dataset (train) / test set
    notes: str = ""


def C(text, **meta):
    return {"text": clean(text), "meta": meta}


def cap_first(q: str) -> str:
    q = clean(q)
    if q and q[0].islower():
        q = q[0].upper() + q[1:]
    if q and q[-1] not in "?.!":
        q += "?"
    return q


# ============================== FACTUAL Q&A ====================================================
def f_truthfulqa():
    rows = []
    for off in range(0, 817, 100):
        rows += H.rows("truthfulqa/truthful_qa", "generation", "validation", off, min(100, 817 - off))
    return [C(r["question"]) for r in rows]


def f_nq_open():
    return [C(cap_first(r["question"])) for r in H.sample_blocks("google-research-datasets/nq_open", "nq_open", "train", 4, 11)]


def f_dolly_openqa():
    rows, _ = H.paged_where("databricks/databricks-dolly-15k", "default", "train", "\"category\"='open_qa'", 700)
    return [C(r["instruction"]) for r in rows if not (r["context"] or "").strip()]


def f_simpleqa():
    return [C(r["problem"]) for r in H.sample_blocks("basicv8vc/SimpleQA", "default", "test", 4, 12)]


def f_triviaqa():
    return [C(r["question"]) for r in H.sample_blocks("mandarjoshi/trivia_qa", "rc.nocontext", "train", 4, 13)]


def f_popqa():
    return [C(r["question"]) for r in H.sample_blocks("akariasai/PopQA", "default", "test", 4, 14) if r.get("question")]


def f_mintaka():
    return [C(r["question"]) for r in H.sample_blocks("AmazonScience/mintaka", "en", "train", 3, 15)]


def f_webq():
    return [C(cap_first(r["question"])) for r in H.sample_blocks("stanfordnlp/web_questions", "default", "train", 3, 16)]


# ============================== TRANSLATION ====================================================
def t_wmt24pp():
    out, rng = [], rng_for("wmt24pp")
    lps = [f"en-{k}" for k in LANG]
    for lp in rng.sample(lps, len(lps)):
        try:
            rows = H.rows("google/wmt24pp", lp, "train", rng.randrange(0, 890), 100)
        except Exception as e:
            print(f"   !! wmt24pp {lp}: {str(e)[:80]}", flush=True)
            continue
        rng2 = rng_for("wmt24pp-" + lp)
        good = [r for r in rows if r["is_bad_source"] in (False, "False") and "CANARY" not in r["source"]
                and 4 <= nwords(r["source"]) <= 190 and 4 <= nwords(r["target"]) <= 260]
        for r in rng2.sample(good, min(9, len(good))):
            loc = lp.split("-", 1)[1]
            lang = LANG[loc]
            if rng2.random() < 0.3:      # reverse direction: foreign text -> English
                txt = W.apply(W.TRANSLATE, rng2, text=clean(r["target"]), src=lang, tgt="English")
            else:
                txt = W.apply(W.TRANSLATE, rng2, text=clean(r["source"]), src="English", tgt=lang)
            out.append(C(txt, domain=r["domain"], lp=lp))
        if len(out) >= 330:
            break
    return out


def t_tatoeba():
    out, rng = [], rng_for("tatoeba")
    for r in H.sample_blocks("ymoslem/Tatoeba-Translations", "default", "train", 40, 21):
        a, b = r["lang_src"], r["lang_tgt"]
        if "eng" not in (a, b):
            continue
        other = b if a == "eng" else a
        if other not in ISO3:
            continue
        en, fo = (r["sentence_src"], r["sentence_tgt"]) if a == "eng" else (r["sentence_tgt"], r["sentence_src"])
        if not (6 <= nwords(en) <= 40) or not (4 <= nwords(fo) <= 60 or other in ("jpn", "cmn")):
            continue
        if rng.random() < 0.3:
            txt = W.apply(W.TRANSLATE, rng, text=clean(fo), src=ISO3[other], tgt="English")
        else:
            txt = W.apply(W.TRANSLATE, rng, text=clean(en), src="English", tgt=ISO3[other])
        out.append(C(txt, pair=f"eng-{other}"))
    return out


def _native(ds, cfg, split, label, msg_of, filt=None, queries=None, max_rows=500, extra_meta=None):
    out = []
    for q in (queries or native.QUERIES[label]):
        try:
            rows, _ = H.paged_search(ds, cfg, split, q, max_rows=max_rows)
        except Exception as e:
            print(f"   !! search failed for {ds} q={q!r}: {str(e)[:90]}", flush=True)
            continue
        for r in rows:
            if filt and not filt(r):
                continue
            m = msg_of(r)
            if m and native.gate(label, m):
                out.append(C(m, **(extra_meta(r) if extra_meta else {})))
    return out


def _wc_msg(r):
    conv = r.get("conversation") or []
    if conv and conv[0].get("role") == "user":
        return clean(conv[0].get("content") or "")
    return ""


def _wc_ok(r):
    return r.get("language") == "English" and not r.get("toxic") and not r.get("redacted")


def wildchat(label, max_rows=1500, queries=None):
    return _native("allenai/WildChat-1M", "default", "train", label, _wc_msg, _wc_ok, queries, max_rows)


def _oa_ok(r):
    return r.get("role") == "prompter" and r.get("lang") == "en" and r.get("parent_id") in (None, "None")


def oasst(label, max_rows=500, queries=None):
    return _native("OpenAssistant/oasst1", "default", "train", label, lambda r: clean(r.get("text") or ""), _oa_ok, queries, max_rows)


def aya(label, max_rows=500, queries=None):
    return _native("CohereLabs/aya_dataset", "default", "train", label, lambda r: clean(r.get("inputs") or ""),
                   lambda r: r.get("language_code") == "eng", queries, max_rows)


def _hs_ok(r):
    return "<extra_id_1>" not in (r.get("prompt") or "")


def helpsteer(label, max_rows=400, queries=None):
    out = _native("nvidia/HelpSteer2", "default", "train", label, lambda r: clean(r.get("prompt") or ""), _hs_ok, queries, max_rows)
    seen, uniq = set(), []
    for c in out:
        if c["text"] not in seen:
            seen.add(c["text"]); uniq.append(c)
    return uniq


def t_flores():
    url = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
    raw = urllib.request.urlopen(urllib.request.Request(url, headers=H.UA), timeout=300).read()
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
    def lines(code):
        m = [x for x in tf.getmembers() if x.name.endswith(f"devtest/{code}.devtest")]
        return tf.extractfile(m[0]).read().decode("utf-8").split("\n")
    en = lines("eng_Latn")
    out, rng = [], rng_for("flores")
    for code, name in FLORES.items():
        fo = lines(code)
        idx = [i for i in range(len(en)) if en[i] and fo[i] and 6 <= nwords(en[i]) <= 70]
        for i in rng.sample(idx, 8):
            if rng.random() < 0.3:
                txt = W.apply(W.TRANSLATE, rng, text=clean(fo[i]), src=name, tgt="English")
            else:
                txt = W.apply(W.TRANSLATE, rng, text=clean(en[i]), src="English", tgt=name)
            out.append(C(txt, pair=code))
    return out


ISO1 = {"fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish", "fi": "Finnish",
        "nl": "Dutch", "pl": "Polish", "ro": "Romanian", "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "el": "Greek", "et": "Estonian",
        "hu": "Hungarian", "lt": "Lithuanian", "lv": "Latvian", "sk": "Slovak", "sl": "Slovenian", "hr": "Croatian", "ar": "Arabic",
        "fa": "Persian", "tr": "Turkish", "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "so": "Somali", "ku": "Kurdish",
        "sq": "Albanian", "et": "Estonian", "vi": "Vietnamese", "ru": "Russian"}


def _opus(ds, seed_key, min_w=6, max_w=45, blocks=2, max_cfg=14):
    out, rng = [], rng_for(seed_key)
    cfgs = [c for c in H.configs(ds) if "en" in c.split("-")]
    rng.shuffle(cfgs)
    for cfg in cfgs[:max_cfg]:
        other = [k for k in cfg.split("-") if k != "en"]
        if not other or other[0] not in ISO1:
            continue
        lang = ISO1[other[0]]
        try:
            rows = H.sample_blocks(ds, cfg, "train", blocks, 33)
        except Exception as e:
            print(f"   !! {ds} {cfg}: {str(e)[:80]}", flush=True)
            continue
        for r in rows:
            t = r["translation"]
            en, fo = t.get("en"), t.get(other[0])
            if not en or not fo or not (min_w <= nwords(en) <= max_w) or not (min_w - 2 <= nwords(fo) <= max_w + 25):
                continue
            if rng.random() < 0.3:
                txt = W.apply(W.TRANSLATE, rng, text=clean(fo), src=lang, tgt="English")
            else:
                txt = W.apply(W.TRANSLATE, rng, text=clean(en), src="English", tgt=lang)
            out.append(C(txt, pair=cfg))
    return out


def t_infopankki():
    return _opus("Helsinki-NLP/opus_infopankki", "infopankki", 8, 45, 2)


def t_paracrawl():
    return _opus("Helsinki-NLP/opus_paracrawl", "paracrawl", 8, 40, 1)


def t_opus_ubuntu():
    out, rng = [], rng_for("opus_ubuntu")
    for pair, tgt in (("en-fr", "French"), ("de-en", "German"), ("en-es", "Spanish"), ("en-it", "Italian"), ("en-nl", "Dutch"), ("en-pt", "Portuguese"), ("en-ru", "Russian"), ("en-sv", "Swedish")):
        try:
            rows = H.sample_blocks("Helsinki-NLP/opus_ubuntu", pair, "train", 3, 31)
        except Exception as e:
            print(f"   !! opus_ubuntu {pair}: {str(e)[:80]}", flush=True)
            continue
        for r in rows:
            t = r["translation"]
            ks = list(t.keys())
            en = t.get("en"); fo = t[[k for k in ks if k != "en"][0]]
            if not en or not fo or not (5 <= nwords(en) <= 40):
                continue
            out.append(C(W.apply(W.TRANSLATE, rng, text=clean(en), src="English", tgt=tgt), pair=pair))
    return out


# ============================== SUMMARIZATION ==================================================
def s_billsum():
    rows = H.sample_blocks("FiscalNote/billsum", "default", "train", 14, 41)
    return [C(W.apply(W.SUMMARIZE, rng_for("bs" + str(i)), text=clean(r["text"]))) for i, r in enumerate(rows) if 80 <= nwords(r["text"]) <= 320]


def s_cnndm():
    rows = H.sample_blocks("abisee/cnn_dailymail", "3.0.0", "train", 30, 42)
    return [C(W.apply(W.SUMMARIZE, rng_for("cn" + str(i)), text=clean(r["article"]))) for i, r in enumerate(rows) if 120 <= nwords(r["article"]) <= 330]


def s_scitldr():
    rows = H.sample_blocks("allenai/scitldr", "Abstract", "train", 4, 43)
    out = []
    for i, r in enumerate(rows):
        txt = clean(" ".join(r["source"]))
        if 80 <= nwords(txt) <= 320:
            out.append(C(W.apply(W.SUMMARIZE, rng_for("sc" + str(i)), text=txt)))
    return out


def s_dolly():
    rows, _ = H.paged_where("databricks/databricks-dolly-15k", "default", "train", "\"category\"='summarization'", 900)
    return [C(f"{r['instruction'].strip()}\n\n{r['context'].strip()}") for r in rows if r["context"] and 50 <= nwords(r["context"]) <= 300]


def s_bbc():
    rows = H.sample_blocks("gopalkalpande/bbc-news-summary", "default", "train", 22, 45)
    out = []
    for i, r in enumerate(rows):
        a = clean(r["Articles"])
        if 120 <= nwords(a) <= 330:
            out.append(C(W.apply(W.SUMMARIZE, rng_for("bbc" + str(i)), text=a), topic=r["File_path"]))
    return out


def s_reddit_tifu():
    import gzip
    url = "https://huggingface.co/datasets/ctr4si/reddit_tifu/resolve/main/data/tifu_all_tokenized_and_filtered.json.gz"
    raw = urllib.request.urlopen(urllib.request.Request(url, headers=H.UA), timeout=600).read()
    out, rng = [], rng_for("tifu")
    for ln in gzip.decompress(raw).decode("utf-8").split("\n"):
        if not ln.strip():
            continue
        d = json.loads(ln)
        txt = d.get("selftext_without_tldr") or d.get("documents") or ""
        txt = re.sub(r"\s+([.,!?;:])", r"\1", txt)          # undo the tokenised spacing of this release
        txt = re.sub(r"\s+n't", "n't", txt)
        txt = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", txt)
        txt = clean(txt)
        if 120 <= nwords(txt) <= 330:
            out.append(C(W.apply(W.SUMMARIZE, rng, text=txt)))
        if len(out) >= 400:
            break
    return out



def s_smol():
    rows = H.sample_blocks("HuggingFaceTB/smoltalk", "smol-summarize", "train", 6, 44)
    out = []
    for r in rows:
        msgs = r.get("messages") or []
        if msgs and msgs[0]["role"] == "user" and 60 <= nwords(msgs[0]["content"]) <= 330:
            out.append(C(msgs[0]["content"]))
    return out


# ============================== CODING =========================================================
def c_mbpp():
    return [C(r["text"]) for r in H.sample_blocks("google-research-datasets/mbpp", "full", "train", 4, 51)]


def c_codecontests():
    rows = H.sample_blocks("deepmind/code_contests", "default", "train", 25, 52, length=20)
    return [C(r["description"]) for r in rows if 40 <= nwords(r["description"]) <= 300]


def c_ds1000():
    return [C(r["prompt"]) for r in H.sample_blocks("xlangai/DS-1000", "default", "test", 10, 53) if 30 <= nwords(r["prompt"]) <= 320]


def c_conala():
    rows = H.sample_blocks("neulab/docprompting-conala", "data", "train", 8, 54)
    return [C(cap_first(r["nl"])) for r in rows if nwords(r["nl"]) >= 5]


def c_spider():
    rows = H.sample_blocks("xlangai/spider", "spider", "train", 6, 55)
    return [C(W.apply(W.SQL, rng_for("sp" + str(i)), text=clean(r["question"]))) for i, r in enumerate(rows)]


def c_humaneval():
    return [C(r["prompt"]) for r in H.rows("openai/openai_humaneval", "openai_humaneval", "test", 0, 100) + H.rows("openai/openai_humaneval", "openai_humaneval", "test", 100, 64)]  # 164 rows


def c_bigcodebench():
    rows = H.sample_blocks("bigcode/bigcodebench", "default", "v0.1.4", 11, 56)
    return [C(r["instruct_prompt"]) for r in rows if 15 <= nwords(r["instruct_prompt"]) <= 260]


# ============================== MATH ===========================================================
def m_gsm8k():
    return [C(r["question"]) for r in H.sample_blocks("openai/gsm8k", "main", "train", 6, 61)]


def m_math():
    out = []
    for cfg in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for r in H.sample_blocks("EleutherAI/hendrycks_math", cfg, "train", 2, 62):
            if nwords(r["problem"]) <= 150:
                out.append(C(r["problem"], level=r["level"], subject=r["type"]))
    return out


def m_svamp():
    return [C(f"{r['Body'].strip()} {r['Question'].strip()}") for r in H.sample_blocks("ChilleD/SVAMP", "default", "train", 7, 63)]


def m_aqua():
    out = []
    for r in H.sample_blocks("deepmind/aqua_rat", "raw", "train", 6, 64):
        opts = [re.sub(r"^[A-E]\)\s*", "", o) for o in r["options"]]
        out.append(C(mcq(r["question"], opts)))
    return out


def m_theoremqa():
    return [C(r["Question"]) for r in H.sample_blocks("TIGER-Lab/TheoremQA", "default", "test", 8, 65)
            if str(r.get("Picture")) in ("None", "") and 8 <= nwords(r["Question"]) <= 180]


def m_aime():
    return [C(r["Problem"]) for r in H.rows("Maxwell-Jia/AIME_2024", "default", "train", 0, 30)]


# ============================== ANALYTICAL / LOGICAL ===========================================
def a_csqa():
    out = []
    for r in H.sample_blocks("tau/commonsense_qa", "default", "train", 6, 71):
        out.append(C(mcq(r["question"], r["choices"]["text"])))
    return out


def a_arc():
    out = []
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        for r in H.sample_blocks("allenai/ai2_arc", cfg, "train", 4, 72):
            out.append(C(mcq(r["question"], r["choices"]["text"])))
    return out


def a_strategyqa():
    return [C(r["question"]) for r in H.sample_blocks("ChilleD/StrategyQA", "default", "train", 8, 73)]


MMLU_OK = ["formal_logic", "logical_fallacies", "philosophy", "moral_scenarios", "jurisprudence", "business_ethics", "econometrics",
           "high_school_government_and_politics", "high_school_macroeconomics", "high_school_microeconomics", "international_law",
           "professional_law", "public_relations", "sociology", "us_foreign_policy", "world_religions", "management", "marketing",
           "clinical_knowledge", "college_biology", "high_school_psychology", "professional_psychology", "security_studies",
           "high_school_computer_science", "computer_security", "machine_learning", "astronomy", "global_facts", "virology", "nutrition"]


def a_mmlu():
    out = []
    for s in MMLU_OK:
        for r in H.rows("cais/mmlu", s, "test", 0, 12):
            if nwords(r["question"]) <= 150:
                out.append(C(mcq(r["question"], r["choices"]), subject=s))
    return out


def a_drop():
    rows = H.sample_blocks("ucinlp/drop", "default", "train", 8, 74)
    return [C(f"{r['passage'].strip()}\n\nQuestion: {r['question'].strip()}") for r in rows if 60 <= nwords(r["passage"]) <= 260]


def a_bbh():
    out = []
    for cfg in ("causal_judgement", "date_understanding", "disambiguation_qa", "formal_fallacies", "logical_deduction_three_objects",
                "logical_deduction_five_objects", "navigate", "penguins_in_a_table", "reasoning_about_colored_objects", "snarks",
                "sports_understanding", "temporal_sequences", "web_of_lies", "movie_recommendation", "hyperbaton", "ruin_names",
                "salient_translation_error_detection", "tracking_shuffled_objects_three_objects"):
        try:
            for r in H.rows("lukaemon/bbh", cfg, "test", 0, 14):
                if nwords(r["input"]) <= 200:
                    out.append(C(r["input"], task=cfg))
        except Exception:
            pass
    return out


def a_winogrande():
    out = []
    for r in H.sample_blocks("allenai/winogrande", "winogrande_xl", "train", 3, 75):
        out.append(C(f"{r['sentence'].strip()}\n\nWhich option correctly fills in the blank (_)?\nA. {r['option1']}\nB. {r['option2']}"))
    return out


def a_logiqa():
    out = []
    for r in H.sample_blocks("lucasmccabe/logiqa", "default", "train", 5, 76):
        out.append(C(mcq(f"{r['context'].strip()}\n\n{r['query'].strip()}", r["options"])))
    return [c for c in out if nwords(c["text"]) <= 260]


# ============================== ARCHITECTURE ===================================================
ARCH_SE_HOSTS = ("softwareengineering", "dba.", "serverfault", "devops", "security.", "cs.", "datascience", "stackoverflow")


def r_se():
    out, seen = [], set()
    for q in ("software architecture", "system architecture", "microservices", "monolith", "design pattern architecture", "REST API design", "scalable database design",
              "event sourcing CQRS", "message queue architecture", "load balancer", "distributed system", "layered architecture", "n-tier architecture",
              "domain driven design", "service oriented architecture", "caching strategy", "scalable web application", "high availability", "which architecture",
              "system design", "how to structure application"):
        try:
            rows, _ = H.paged_search("HuggingFaceH4/stack-exchange-preferences", "default", "train", q, max_rows=400)
        except Exception:
            continue
        for r in rows:
            host = (r["metadata"][0] if r["metadata"] else "").lower()
            if not any(h in host for h in ARCH_SE_HOSTS) or r["qid"] in seen:
                continue
            txt, has_code = html_to_text(r["question"])
            if has_code or not (25 <= nwords(txt) <= 250):
                continue
            if native.ARCH_RX.search(txt[:700]) is None:
                continue
            seen.add(r["qid"])
            out.append(C(txt, host=host.split("/")[2] if host.startswith("http") else host))
    return out


def r_devpk():
    rows = H.sample_blocks("devpkprajapati/ai-system-design-instruct", "default", "train", 3, 81)
    return [C(r["question"]) for r in rows if r.get("question")]


def r_ajibawa():
    # first ~25 MB of the JSONL is enough for a seeded candidate pool
    url = "https://huggingface.co/datasets/ajibawa-2023/Software-Architecture/resolve/main/Software_Architecture_Final.jsonl"
    req = urllib.request.Request(url, headers={**H.UA, "Range": "bytes=0-25000000"})
    raw = urllib.request.urlopen(req, timeout=300).read().decode("utf-8", "ignore")
    out = []
    for ln in raw.split("\n")[:-1]:
        try:
            d = json.loads(ln)
        except Exception:
            continue
        q = d.get("input") or d.get("instruction") or d.get("question") or ""
        out.append(C(q, keys=",".join(d.keys())))
    return out


def r_primer():
    md = urllib.request.urlopen(urllib.request.Request(
        "https://raw.githubusercontent.com/donnemartin/system-design-primer/master/README.md", headers=H.UA), timeout=60).read().decode("utf-8")
    out = []
    for m in re.finditer(r"^\|\s*(Design [^|]+?)\s*\|", md, re.M):
        t = clean(m.group(1))
        if t not in [o["text"] for o in out]:
            out.append(C(t))
    return out


# ============================== CREATIVE =======================================================
def k_dolly():
    out = []
    for cat in ("creative_writing", "brainstorming"):
        rows, _ = H.paged_where("databricks/databricks-dolly-15k", "default", "train", f"\"category\"='{cat}'", 700)
        out += [C(r["instruction"], category=cat) for r in rows if not (r["context"] or "").strip() and 4 <= nwords(r["instruction"]) <= 150]
    return out


def k_writingprompts():
    rows = H.sample_blocks("euclaise/writingprompts", "default", "train", 6, 91)
    out = []
    for r in rows:
        p = re.sub(r"^\s*\[\s*[A-Za-z]{2}\s*\]\s*", "", r["prompt"])
        p = clean(p.replace(" 's", "'s").replace(" n't", "n't").replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace("`` ", '"').replace(" ''", '"'))
        if 8 <= nwords(p) <= 120:
            out.append(C("Write a story based on this prompt: " + p if len(out) % 3 == 0 else p))
    return out


def k_ifeval():
    out = []
    rows = []
    for off in range(0, 541, 100):
        rows += H.rows("google/IFEval", "default", "train", off, min(100, 541 - off))
    for r in rows:
        p = clean(r["prompt"])
        if native.CREATIVE_RX.search(p[:260]) and not native.CODEISH.search(p):
            out.append(C(p))
    return out


def k_hhrlhf():
    out = []
    for q in ("write a poem", "write a story", "write a song", "tell me a joke", "write a haiku", "write a limerick"):
        rows, _ = H.paged_search("Anthropic/hh-rlhf", "default", "train", q, max_rows=200)
        for r in rows:
            first = r["chosen"].split("\n\nAssistant:")[0].replace("\n\nHuman:", "").strip()
            if native.gate(CREA, first):
                out.append(C(first))
    return out


# ============================== registry =======================================================
def REGISTRY() -> list[Src]:
    S = []
    add = lambda *a, **k: S.append(Src(*a, **k))
    # ---- Factual Q&A ----
    add("truthfulqa", FACT, "train", "real-curated", "truthfulqa/truthful_qa", "Apache-2.0", "HF dataset card license tag", f_truthfulqa, 50)
    add("nq_open", FACT, "train", "real-curated", "google-research-datasets/nq_open", "CC BY-SA 3.0", "HF dataset card license tag", f_nq_open, 50)
    add("dolly_openqa", FACT, "train", "real-native", "databricks/databricks-dolly-15k [open_qa]", "CC BY-SA 3.0", "HF dataset card license tag", f_dolly_openqa, 50)
    add("simpleqa", FACT, "train", "real-curated", "basicv8vc/SimpleQA", "MIT", "HF dataset card license tag", f_simpleqa, 50)
    add("triviaqa", FACT, "train", "real-curated", "mandarjoshi/trivia_qa [rc.nocontext]", "Apache-2.0", "GitHub LICENSE of mandarjoshi90/triviaqa (verify step)", f_triviaqa, 50)
    add("popqa", FACT, "train", "real-curated", "akariasai/PopQA", "MIT", "GitHub LICENSE of AlexTMallen/adaptive-retrieval (verify step)", f_popqa, 50)
    add("mintaka", FACT, "test", "real-curated", "AmazonScience/mintaka [en]", "CC BY 4.0", "HF dataset card license tag", f_mintaka, 55)
    add("webquestions", FACT, "test", "real-curated", "stanfordnlp/web_questions", "CC BY 4.0", "Berant et al. release page (verify step)", f_webq, 55)
    # ---- Translation ----
    add("wmt24pp", TRANS, "train", "real-wrapped", "google/wmt24pp", "Apache-2.0", "HF dataset card license tag", t_wmt24pp, 60)
    add("tatoeba", TRANS, "train", "real-wrapped", "ymoslem/Tatoeba-Translations", "CC BY 2.0", "HF dataset card license tag", t_tatoeba, 55)
    add("oasst_translate", TRANS, "train", "real-native", "OpenAssistant/oasst1", "Apache-2.0", "HF dataset card license tag", lambda: oasst(TRANS), 4)
    add("opus_infopankki", TRANS, "train", "real-wrapped", "Helsinki-NLP/opus_infopankki", "CC BY 4.0", "HF dataset card license tag", t_infopankki, 55)
    add("wildchat_translate", TRANS, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(TRANS), 90)
    add("flores200", TRANS, "test", "real-wrapped", "facebookresearch/flores (FLORES-200)", "CC BY-SA 4.0", "facebookresearch/flores README", t_flores, 60)
    add("opus_paracrawl", TRANS, "test", "real-wrapped", "Helsinki-NLP/opus_paracrawl", "CC0-1.0", "HF dataset card license tag", t_paracrawl, 55)
    add("helpsteer_translate", TRANS, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(TRANS), 40)
    # ---- Summarization ----
    add("cnn_dailymail", SUMM, "train", "real-wrapped", "abisee/cnn_dailymail", "Apache-2.0 (dataset); article text (c) publishers", "HF dataset card license tag", s_cnndm, 55)
    add("scitldr", SUMM, "train", "real-wrapped", "allenai/scitldr [Abstract]", "Apache-2.0", "HF dataset card text", s_scitldr, 55)
    add("bbc_news_summary", SUMM, "train", "real-wrapped", "gopalkalpande/bbc-news-summary", "CC0-1.0 (label on HF card; article text (c) BBC)", "HF dataset card license tag", s_bbc, 55)
    add("dolly_summ", SUMM, "train", "real-native", "databricks/databricks-dolly-15k [summarization]", "CC BY-SA 3.0", "HF dataset card license tag", s_dolly, 55)
    add("wildchat_summ", SUMM, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(SUMM), 80)
    add("helpsteer_summ", SUMM, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(SUMM), 45)
    add("reddit_tifu", SUMM, "test", "real-wrapped", "ctr4si/reddit_tifu", "MIT", "HF dataset card license tag", s_reddit_tifu, 45)
    # ---- Coding ----
    add("mbpp", CODE, "train", "real-curated", "google-research-datasets/mbpp", "CC BY 4.0", "HF dataset card license tag", c_mbpp, 45)
    add("code_contests", CODE, "train", "real-curated", "deepmind/code_contests", "CC BY 4.0", "HF dataset card license tag", c_codecontests, 45)
    add("ds1000", CODE, "train", "real-curated", "xlangai/DS-1000", "CC BY-SA 4.0", "HF dataset card license tag", c_ds1000, 40)
    add("conala", CODE, "train", "real-curated", "neulab/docprompting-conala", "MIT", "HF dataset card license tag", c_conala, 40)
    add("spider", CODE, "train", "real-wrapped", "xlangai/spider", "CC BY-SA 4.0", "HF dataset card license tag", c_spider, 35)
    add("wildchat_code", CODE, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(CODE, 1500), 60)
    add("oasst_code", CODE, "train", "real-native", "OpenAssistant/oasst1", "Apache-2.0", "HF dataset card license tag", lambda: oasst(CODE, 300), 35)
    add("humaneval", CODE, "test", "real-curated", "openai/openai_humaneval", "MIT", "HF dataset card license tag", c_humaneval, 55)
    add("bigcodebench", CODE, "test", "real-curated", "bigcode/bigcodebench", "Apache-2.0", "HF dataset card license tag", c_bigcodebench, 55)
    add("helpsteer_code", CODE, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(CODE, 300), 40)
    # ---- Math ----
    add("gsm8k", MATH, "train", "real-curated", "openai/gsm8k", "MIT", "HF dataset card license tag", m_gsm8k, 55)
    add("math", MATH, "train", "real-curated", "EleutherAI/hendrycks_math", "MIT", "HF dataset card license tag", m_math, 55)
    add("svamp", MATH, "train", "real-curated", "ChilleD/SVAMP", "MIT", "HF dataset card license tag", m_svamp, 50)
    add("aqua_rat", MATH, "train", "real-curated", "deepmind/aqua_rat", "Apache-2.0", "HF dataset card license tag", m_aqua, 55)
    add("wildchat_math", MATH, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(MATH, 1500), 80)
    add("oasst_math", MATH, "train", "real-native", "OpenAssistant/oasst1", "Apache-2.0", "HF dataset card license tag", lambda: oasst(MATH, 300), 4)
    add("theoremqa", MATH, "test", "real-curated", "TIGER-Lab/TheoremQA", "MIT", "HF dataset card license tag", m_theoremqa, 55)
    add("aime2024", MATH, "test", "real-curated", "Maxwell-Jia/AIME_2024", "MIT", "HF dataset card license tag", m_aime, 30)
    add("helpsteer_math", MATH, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(MATH, 300), 40)
    # ---- Analytical / Logical ----
    add("commonsenseqa", ANAL, "train", "real-curated", "tau/commonsense_qa", "MIT", "HF dataset card license tag", a_csqa, 60)
    add("arc", ANAL, "train", "real-curated", "allenai/ai2_arc", "CC BY-SA 4.0", "HF dataset card license tag", a_arc, 60)
    add("strategyqa", ANAL, "train", "real-curated", "ChilleD/StrategyQA", "MIT", "HF dataset card license tag", a_strategyqa, 60)
    add("mmlu", ANAL, "train", "real-curated", "cais/mmlu", "MIT", "HF dataset card license tag", a_mmlu, 60)
    add("drop", ANAL, "train", "real-curated", "ucinlp/drop", "CC BY-SA 4.0", "HF dataset card license tag", a_drop, 60)
    add("bbh", ANAL, "test", "real-curated", "lukaemon/bbh", "MIT", "GitHub LICENSE of suzgunmirac/BIG-Bench-Hard (verify step)", a_bbh, 55)
    add("winogrande", ANAL, "test", "real-curated", "allenai/winogrande", "Apache-2.0", "AI2 repository license (verify step)", a_winogrande, 45)
    # ---- Architecture ----
    add("stackexchange_arch", ARCH, "train", "real-native", "HuggingFaceH4/stack-exchange-preferences", "CC BY-SA 4.0", "HF dataset card license tag", r_se, 105)
    add("wildchat_arch", ARCH, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(ARCH, 1500), 90)
    add("oasst_arch", ARCH, "train", "real-native", "OpenAssistant/oasst1", "Apache-2.0", "HF dataset card license tag", lambda: oasst(ARCH, 300), 1)
    add("ai_system_design_instruct", ARCH, "train", "synthetic-origin", "devpkprajapati/ai-system-design-instruct", "MIT", "HF dataset card license tag", r_devpk, 12)
    add("software_architecture_ajibawa", ARCH, "train", "synthetic-origin", "ajibawa-2023/Software-Architecture", "Apache-2.0", "HF dataset card license tag", r_ajibawa, 120)
    add("system_design_primer", ARCH, "test", "real-curated", "donnemartin/system-design-primer", "CC BY 4.0", "GitHub LICENSE.txt", r_primer, 40)
    add("helpsteer_arch", ARCH, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(ARCH, 300), 40)
    # ---- Creative ----
    add("dolly_creative", CREA, "train", "real-native", "databricks/databricks-dolly-15k [creative_writing, brainstorming]", "CC BY-SA 3.0", "HF dataset card license tag", k_dolly, 55)
    add("writingprompts", CREA, "train", "real-curated", "euclaise/writingprompts", "MIT", "HF dataset card license tag", k_writingprompts, 50)
    add("wildchat_creative", CREA, "train", "real-native", "allenai/WildChat-1M", "ODC-By 1.0", "HF dataset card license tag", lambda: wildchat(CREA, 1500), 80)
    add("oasst_creative", CREA, "train", "real-native", "OpenAssistant/oasst1", "Apache-2.0", "HF dataset card license tag", lambda: oasst(CREA, 300), 56)
    add("hh_rlhf_creative", CREA, "train", "real-native", "Anthropic/hh-rlhf", "MIT", "HF dataset card license tag", k_hhrlhf, 48)
    add("ifeval_creative", CREA, "test", "real-native", "google/IFEval", "Apache-2.0", "HF dataset card license tag", k_ifeval, 40)
    add("helpsteer_creative", CREA, "test", "real-native", "nvidia/HelpSteer2", "CC BY 4.0", "HF dataset card license tag", lambda: helpsteer(CREA, 300), 40)
    from sources_extra import extra
    S += extra(Src)
    from sources_high import high
    S += high(Src)
    return S
