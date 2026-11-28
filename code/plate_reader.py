
"""Final plate reader from 01_plates (r4 settings). Usage: import plate_reader as pr; pr.init_ocr()"""
import re, difflib
import numpy as np, cv2
from collections import Counter, defaultdict

# final settings from the lp_4 / lp_5 experiments
CFG = dict(imgsz=1280, conf=0.25, margin=0.10, min_w=55, top_k=5, max_w_frac=0.4, wide_margin=0.5, min_agree=5, pool=10)   # accept a read if the 5 widest crops agree OR the 5 widest non-edge crops agree (pool of 10)
ALLOWED = re.compile(r"[\d\-\.\s·:;,|/]+")
LETTER2DIGIT = str.maketrans({"B": "8", "O": "0", "o": "0", "I": "1", "l": "1", "S": "5"})
_ocr, _reader = None, None

def init_ocr(gpu=True):
    # PaddleOCR 3.x (enable_mkldnn=False avoids the oneDNN error) for digits, EasyOCR ar+en for the country text
    global _ocr, _reader
    if _ocr is None:
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                         use_textline_orientation=False, enable_mkldnn=False)
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["ar", "en"], gpu=gpu)

# ---------- plate digits (Rule B) ----------
def vote(reads):
    # majority read among the non-empty reads, tie -> longest; "" when nothing was read
    reads = [r for r in reads if r]
    if not reads:
        return ""
    c = Counter(reads); top = max(c.values())
    return max((r for r, n in c.items() if n == top), key=len)

def read_lines(img):
    # PaddleOCR lines of one BGR image as (text, score, cx, cy, h)
    out = []
    for r in _ocr.predict(img):
        polys = r.get("rec_polys")
        if polys is None:
            polys = r.get("dt_polys")
        for i, (t, s) in enumerate(zip(r["rec_texts"], r["rec_scores"])):
            if polys is not None and i < len(polys):
                p = np.array(polys[i])
                out.append((t, s, p[:, 0].mean(), p[:, 1].mean(), max(1.0, p[:, 1].max() - p[:, 1].min())))
            else:
                out.append((t, s, 0.0, 0.0, 1.0))
    return out

def order_lines(lines):
    # top-to-bottom rows, left-to-right inside a row (keeps two-line plates in order)
    if not lines:
        return []
    lines = sorted(lines, key=lambda l: l[3]); rows, cur = [], [lines[0]]
    for l in lines[1:]:
        if abs(l[3] - cur[0][3]) < 0.5 * cur[0][4]:
            cur.append(l)
        else:
            rows.append(cur); cur = [l]
    rows.append(cur)
    return [l for row in rows for l in sorted(row, key=lambda l: l[2])]

def clean_line(text):
    # strip junk at both edges, map look-alike letters to digits; refuse lines with fewer than 3 real digits
    if len(re.findall(r"\d", text)) < 3:
        return None
    t = re.sub(r"^[^\dBOoIlS]+|[^\dBOoIlS]+$", "", text).translate(LETTER2DIGIT)
    return t if ALLOWED.fullmatch(t) and re.search(r"\d", t) else None

def plate_format_ok(digits):
    # Jordanian plate: 1-2 digits + 1-5 digits -> 2..7 digits in total
    return 2 <= len(digits) <= 7

def rule_b(img):
    # final Rule B: old filter first; clean_line only for lines the old filter rejects; then the format check
    keep = []
    for l in read_lines(img):
        if l[1] < 0.8:
            continue
        if ALLOWED.fullmatch(l[0]) and re.search(r"\d", l[0]):
            keep.append(l)
        else:
            c = clean_line(l[0])
            if c:
                keep.append((c,) + tuple(l[1:]))
    digits = "".join(re.sub(r"\D", "", l[0]) for l in order_lines(keep))
    return digits if plate_format_ok(digits) else ""

# ---------- country ----------
COUNTRIES = {
    "Jordan": ["الاردن", "المملكه الاردنيه", "JORDAN"], "Kuwait": ["الكويت", "دوله الكويت", "KUWAIT"],
    "Egypt": ["مصر", "EGYPT"], "Saudi Arabia": ["السعوديه", "المملكه العربيه السعوديه", "KSA", "SAUDI"],
    "Iraq": ["العراق", "IRAQ"], "Palestine": ["فلسطين", "PALESTINE"], "Syria": ["سوريا", "SYRIA"],
    "Lebanon": ["لبنان", "LEBANON"], "UAE": ["الامارات", "UAE"], "Qatar": ["قطر", "QATAR"],
}
MIN_SCORE, MIN_MARGIN = 1.00, 0.15

def easy_lines(crop):
    # EasyOCR on a 320px-wide upscale of the crop -> list of (text, confidence)
    h, w = crop.shape[:2]
    img = cv2.resize(crop, (320, max(1, int(h * 320 / max(w, 1)))), interpolation=cv2.INTER_CUBIC)
    return [(t, c) for _, t, c in _reader.readtext(img)]

def norm_text(s):
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)
    for a in "أإآ":
        s = s.replace(a, "ا")
    s = s.replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\u0621-\u064A A-Za-z]", "", s).upper().strip()

def line_scores(text):
    # best fuzzy score per country for one OCR line; keywords shorter than 5 letters need an exact token
    t = norm_text(text); toks = t.split()
    cands = [t] + toks + [" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)]
    out = {}
    for country, kws in COUNTRIES.items():
        best_s = 0.0
        for kw in kws:
            k = norm_text(kw)
            for c in cands:
                if not c:
                    continue
                r = (1.0 if c == k else 0.0) if len(k) < 5 else difflib.SequenceMatcher(None, c, k).ratio()
                best_s = max(best_s, r)
        out[country] = best_s
    return out

def decide(all_lines):
    # OCR texts of one track -> (country, score) or ("unknown", best score)
    sc = {c: 0.0 for c in COUNTRIES}
    for t in all_lines:
        for c, s in line_scores(t).items():
            sc[c] = max(sc[c], s)
    (c1, s1), (c2, s2) = sorted(sc.items(), key=lambda kv: -kv[1])[:2]
    return (c1, s1) if s1 >= MIN_SCORE and s1 - s2 >= MIN_MARGIN else ("unknown", s1)

def country_of(crops):
    lines = [x for cr in crops for x, _ in easy_lines(cr)] + [l[0] for cr in crops for l in read_lines(cr)]
    return decide(lines)

# ---------- crops and one track ----------
def edge_ok(box, W, H, m=2):
    # False when the plate box touches the frame border (plate may be cut)
    x1, y1, x2, y2 = box
    return x1 > m and y1 > m and x2 < W - m and y2 < H - m

def crops_from_box(frame, box):
    # (width, tight crop, wide crop, not_on_edge) for one plate box, or None if the box fails the size filter
    x1, y1, x2, y2 = map(int, box); H, Wf = frame.shape[:2]; w, h = x2 - x1, y2 - y1
    if w < CFG["min_w"] or h <= 0 or w > CFG["max_w_frac"] * Wf:
        return None
    def cut(m):
        return frame[max(0, y1 - int(m * h)):min(H, y2 + int(m * h)), max(0, x1 - int(m * w)):min(Wf, x2 + int(m * w))].copy()
    return (w, cut(CFG["margin"]), cut(CFG["wide_margin"]), edge_ok(box, Wf, H))

JO_FMT = re.compile(r"^\D*(\d{1,2})\s*[-.:\u00b7]\s*(\d{3,5})\D*$")
JO_CODE, JO_NUM = re.compile(r"^\D*\d{1,2}\D*$"), re.compile(r"^\D*\d{3,5}\D*$")

def jordan_by_format(lines):
    # Jordanian layout: 1-2 digit code + separator + 3-5 digits, on one line or as two separate lines; digits-only runs are NOT accepted
    lines = [t.strip() for t in lines if t and t.strip()]
    if any(JO_FMT.match(t) for t in lines):
        return True
    return any(JO_CODE.match(t) for t in lines) and any(JO_NUM.match(t) for t in lines)

def read_track(items):
    # items: [(width, tight, wide, not_on_edge)] (pass up to CFG["pool"] widest)
    # accepted if the 5 widest crops all read the same plate, OR the 5 widest non-edge crops do
    items = sorted(items, key=lambda t: -t[0])[:CFG["pool"]]
    memo = {}
    def rd(i):
        if i not in memo:
            memo[i] = rule_b(items[i][1])
        return memo[i]
    k = CFG["top_k"]
    views = {"widest": list(range(min(k, len(items)))),
             "non_edge": [i for i, it in enumerate(items) if len(it) < 4 or it[3]][:k]}
    chosen, plate, n_agree = None, "", 0
    for name, view in views.items():
        rs = [rd(i) for i in view]
        if len(rs) >= CFG["min_agree"] and rs[0] and all(r == rs[0] for r in rs):
            chosen, plate, n_agree = name, rs[0], len(rs); break
    if chosen is None:
        rs = [rd(i) for i in views["widest"]]
        plate = vote([r for r in rs if r]); n_agree = sum(1 for r in rs if r and r == plate)
        view = views["widest"]
    else:
        view = views[chosen]
    ct = country_of([items[i][1] for i in view])
    c = ct if ct[0] != "unknown" else country_of([items[i][2] for i in view])
    src_c = "text" if c[0] != "unknown" else "none"
    if c[0] == "unknown" and plate and jordan_by_format([l[0] for i in view for l in read_lines(items[i][1])]):
        c, src_c = ("Jordan", 0.0), "format"
    return {"plate": plate, "n_reads": n_agree, "widest": items[0][0] if items else 0,
            "country": c[0], "country_score": round(float(c[1]), 2), "country_source": src_c,
            "accepted": chosen is not None, "view": chosen}
