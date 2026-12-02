"""Собственное распознавание надписей схем — без внешних программ.

Буквы рисуются шрифтами Windows (Arial, Times, Consolas, Calibri, ГОСТ тип A/B…)
и шрифтами OpenCV, с наклоном, толщиной, размытием и шумом; классификатор —
ближайшие соседи по картинке 16×16 и пропорциям. Слово собирается из букв,
затем исправляется по правилам обозначений схем (R12, VT3, 2,2k, 100n, +5V):
в обозначении сначала буквы, потом цифры; в номинале цифры, потом множитель.

    python ocr.py train             — обучить (learned/ocr.npz)
    python ocr.py test              — точность на отложенных образцах
"""
import math
import os
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "learned" / "ocr.npz"
FONTS = Path("C:/Windows/Fonts")
FONT_FILES = ["arial.ttf", "arialbd.ttf", "ariali.ttf", "ARIALN.TTF", "times.ttf", "timesi.ttf", "cour.ttf",
              "consola.ttf", "calibri.ttf", "tahoma.ttf", "verdana.ttf", "segoeui.ttf", "GOST_A.TTF",
              "GOST_B.TTF", "GOST_AU.ttf", "GOST_BU.ttf", "isocpeur.ttf", "micross.ttf", "lucon.ttf"]
CHARS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghkmnprstuvxyz+-.,/()=~*") + ["μ", "Ω"]
# у многих букв нижний и верхний регистр не различить по одной форме — объединяем
MERGE = {"c": "C", "o": "O", "s": "S", "u": "U", "v": "V", "w": "W", "x": "X", "z": "Z", "p": "P", "k": "k"}
N = 16


def _glyph_pil(ch, font_path, size):
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype(str(font_path), size)
    except OSError:
        return None
    img = Image.new("L", (size * 3, size * 3), 0)
    ImageDraw.Draw(img).text((size // 2, size // 2), ch, fill=255, font=f)
    return np.array(img)


def _glyph_cv(ch, face, scale, th):
    if not ch.isascii():
        return None
    img = np.zeros((90, 90), np.uint8)
    cv2.putText(img, ch, (20, 65), face, scale, 255, th, cv2.LINE_AA)
    return img


def _augment(g, rng):
    """Наклон (курсив), поворот, толщина, размытие, шум, перешаг дискретизации."""
    h, w = g.shape
    sh = rng.uniform(-0.25, 0.25)
    M = np.float32([[1, sh, -sh * h / 2], [0, 1, 0]])
    ang = rng.uniform(-4, 4)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    g = cv2.warpAffine(g, M, (w, h))
    g = cv2.warpAffine(g, R, (w, h))
    k = rng.choice([0, 0, 1, -1])
    if k > 0:
        g = cv2.dilate(g, np.ones((2, 2), np.uint8))
    elif k < 0:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))
    s = rng.choice([rng.uniform(0.12, 0.3), rng.uniform(0.25, 0.8)])   # мелкий кегль, как на скане и фото
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.3, 1.2))
    g = g.astype(np.float32) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 25), g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def features(ink):
    """ink — 0/255, буква белым. Картинка 16×16 по рамке буквы + пропорции."""
    ys, xs = np.nonzero(ink > 100)
    if len(xs) == 0:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    v = cv2.resize(sq, (N, N), interpolation=cv2.INTER_AREA).ravel()
    v /= np.linalg.norm(v) + 1e-6
    fill = float((crop > 100).mean())
    return np.concatenate([v, [math.log((w + 1) / (h + 1)) * 0.6, fill * 0.5]]).astype(np.float32)


def train(n_aug=10, seed=1):
    rng = random.Random(seed)
    X, y, H = [], [], []                              # H — высота буквы относительно «прописной»
    fonts = [FONTS / f for f in FONT_FILES if (FONTS / f).exists()]
    faces = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX]
    for ch in CHARS:
        bases = []
        for f in fonts:
            for size in (28, 40):
                g = _glyph_pil(ch, f, size)
                if g is not None and g.max() > 0:
                    bases.append(g)
        for face in faces:
            g = _glyph_cv(ch, face, 1.6 if face != cv2.FONT_HERSHEY_PLAIN else 3.0, 2)
            if g is not None:
                bases.append(g)
        for g in bases:
            for _ in range(n_aug):
                a = _augment(g, rng)
                _, a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                f = features(a)
                if f is not None:
                    X.append(f)
                    y.append(MERGE.get(ch, ch))
    MODEL.parent.mkdir(exist_ok=True)
    np.savez_compressed(MODEL, X=np.array(X, np.float16), y=np.array(y))
    return len(X), len(fonts)


EXTRA = HERE / "learned" / "ocr_extra.npz"
# сеть, читающая надпись целиком (обучает neural_train.py); SCANNER_OCR_NET — проверить другую, не ставя её
NET = Path(os.environ.get("SCANNER_OCR_NET") or HERE / "learned" / "ocr_net.npz")


_GPU = None


def _gpu():
    """PyTorch на видеокарте, если задано SCANNER_GPU=1 (самоподпись при дообучении); иначе numpy."""
    global _GPU
    if _GPU is None:
        _GPU = False
        if os.environ.get("SCANNER_GPU") == "1":
            try:
                import torch
                if torch.cuda.is_available():
                    _GPU = (torch, {})
            except Exception:
                pass
    return _GPU


def _conv(x, w, pad):
    """Свёртка без PyTorch: x (каналы, высота, ширина), w (выход, вход, высота, ширина)."""
    g = _gpu()
    if g:
        torch, cache = g
        wt = cache.get(id(w))
        if wt is None or wt[0] is not w:
            wt = cache[id(w)] = (w, torch.from_numpy(np.ascontiguousarray(w, np.float32)).cuda())
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()[None]
            return torch.nn.functional.conv2d(xt, wt[1], padding=tuple(pad))[0].cpu().numpy()
    x = np.pad(x, ((0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    win = np.lib.stride_tricks.sliding_window_view(x, w.shape[2:], axis=(1, 2))
    return np.tensordot(win, w, axes=([0, 3, 4], [1, 2, 3])).transpose(2, 0, 1)


def _norm(x, n):
    k = (-1, 1, 1)
    return (x - n["mean"].reshape(k)) / np.sqrt(n["var"].reshape(k) + 1e-5) * n["gamma"].reshape(k) + n["beta"].reshape(k)


class NetReader:
    """Прогон сети из learned/ocr_net.npz на numpy."""
    H = 32

    def __init__(self):
        d = np.load(NET, allow_pickle=False)
        self.alphabet = str(d["alphabet"])
        self.layers = []
        for i in range(int(d["n"])):
            kind = str(d[f"k{i}"])
            if kind == "conv":
                bias = d[f"b{i}"].astype(np.float32) if f"b{i}" in d else None      # в старых файлах сдвигов нет
                self.layers.append(("conv", (d[f"w{i}"].astype(np.float32), bias), tuple(int(v) for v in d[f"p{i}"])))
            elif kind == "norm":
                self.layers.append(("norm", {a: d[f"{a}{i}"].astype(np.float32) for a in ("mean", "var", "gamma", "beta")}, None))
            elif kind == "pool":
                self.layers.append(("pool", int(d[f"p{i}"]), None))
            else:
                self.layers.append(("relu", None, None))

    def read(self, gray):
        """gray — серая вырезка, чернила тёмные. Возвращает текст и среднюю уверенность по знакам."""
        h, w = gray.shape
        k = self.H / h
        nw = max(self.H, min(480, int(round(w * k))))
        g = cv2.resize(gray, (nw, self.H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if -nw % 4:
            g = cv2.copyMakeBorder(g, 0, 0, 0, -nw % 4, cv2.BORDER_REPLICATE)
        x = (255 - g.astype(np.float32))[None] / 255
        for kind, a, b in self.layers:
            if kind == "conv":
                x = _conv(x, a[0], b)
                if a[1] is not None:
                    x = x + a[1].reshape(-1, 1, 1)
            elif kind == "norm":
                x = _norm(x, a)
            elif kind == "relu":
                x = np.maximum(x, 0)
            else:                                       # объединение: высота и, при a == 2, ширина вдвое
                c, ht, wd = x.shape
                y = x[:, :ht // 2 * 2, :wd // a * a]
                x = y.reshape(c, ht // 2, 2, wd // a, a).max(axis=(2, 4))
        p = np.exp(x[:, 0] - x[:, 0].max(axis=0))
        p /= p.sum(axis=0)
        ids, conf = p.argmax(axis=0), p.max(axis=0)
        out, cs, prev = [], [], 0
        for i, q in zip(ids, conf):
            if i and i != prev:
                out.append(self.alphabet[i - 1])
                cs.append(float(q))
            prev = i
        return "".join(out).strip(), float(np.mean(cs)) if cs else 0.0


class OCR:
    def __init__(self):
        self.net = NetReader() if NET.exists() else None
        d = np.load(MODEL, allow_pickle=False)
        X, y = [d["X"].astype(np.float32)], [d["y"]]
        if EXTRA.exists():                              # буквы, вырезанные из настоящих и учебных схем
            e = np.load(EXTRA, allow_pickle=False)
            X.append(e["X"].astype(np.float32))
            y.append(e["y"])
        self.X, self.y = np.concatenate(X), np.concatenate(y)

    def char(self, ink, k=5):
        f = features(ink)
        if f is None:
            return "", 0.0, []
        s = self.X[:, :-2] @ f[:-2] - np.abs(self.X[:, -2] - f[-2]) - 0.5 * np.abs(self.X[:, -1] - f[-1])
        idx = np.argpartition(-s, k)[:k]
        votes = {}
        for i in idx:
            votes[str(self.y[i])] = votes.get(str(self.y[i]), 0) + max(float(s[i]), 0.01)
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])
        tot = sum(votes.values())
        return ranked[0][0], ranked[0][1] / tot, [c for c, _ in ranked]

    @staticmethod
    def _split_wide(boxes, lab, hmax):
        """Слипшиеся буквы: компонент шире ~0,9 высоты строки режем по минимумам
        вертикальной проекции на куски примерно квадратной ширины."""
        out = []
        for b in boxes:
            x0, y0, x1, y1, ids = b
            w = x1 - x0
            if w < 1.2 * hmax or (y1 - y0) < 0.6 * hmax:
                out.append(b)
                continue
            m = np.isin(lab[y0:y1, x0:x1], ids)
            col = m.sum(0).astype(float)
            n = max(2, int(round(w / (0.62 * hmax))))
            cuts = []
            for j in range(1, n):
                c = int(j * w / n)
                lo, hi = max(1, c - int(0.2 * hmax)), min(w - 1, c + int(0.2 * hmax))
                if hi > lo:
                    c = lo + int(np.argmin(col[lo:hi]))
                cuts.append(c)
            edges = [0] + cuts + [w]
            for a, c in zip(edges, edges[1:]):
                if c - a < 2:
                    continue
                sub = m[:, a:c]
                ys = np.nonzero(sub.any(1))[0]
                if len(ys):
                    out.append([x0 + a, y0 + ys[0], x0 + c, y0 + ys[-1] + 1, ids, (a, c)])
        return out

    def word(self, gray, box, vertical=False, glyphs=None):
        """Распознать надпись в рамке box (x0,y0,x1,y1) серой картинки.
        glyphs — список, куда складываются маски букв (для обучения на схемах)."""
        x0, y0, x1, y1 = (int(v) for v in box)
        pad = 3
        crop = gray[max(0, y0 - pad):y1 + pad + 1, max(0, x0 - pad):x1 + pad + 1]
        if crop.size == 0:
            return "", 0.0
        if vertical:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        if self.net is not None and glyphs is None:
            return self.net.read(crop)
        # мелкий текст — увеличить до ~30 пикселей по высоте, иначе буквы слипаются при пороге
        k = max(1.0, min(5.0, 30.0 / max(crop.shape[0], 1)))
        if k > 1.2:
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        comps = [i for i in range(1, n) if st[i, 4] >= 3]
        if not comps:
            return "", 0.0
        hmax = max(st[i, 3] for i in comps)
        # склеить части одной буквы, стоящие друг над другом (i, j, «:»), и отбросить пыль
        boxes = []
        for i in sorted(comps, key=lambda i: st[i, 0]):
            x, y, w, h, a = st[i]
            if h < 0.2 * hmax and w < 0.2 * hmax and a < 6:
                continue
            if boxes and x < boxes[-1][2] - 0.35 * w and (x + w) <= boxes[-1][2] + 0.35 * w:
                b = boxes[-1]
                boxes[-1] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h), b[4] + [i]]
            else:
                boxes.append([x, y, x + w, y + h, [i]])
        boxes = self._split_wide(boxes, lab, hmax)
        out, confs = [], []
        prev_r = None
        for b in boxes:
            bx0, by0, bx1, by1, ids = b[:5]
            m = np.isin(lab[by0:by1, bx0:bx1], ids).astype(np.uint8) * 255
            h = by1 - by0
            if prev_r is not None and bx0 - prev_r > 0.6 * hmax:
                out.append(" ")
            if h < 0.35 * hmax and (bx1 - bx0) < 0.5 * hmax:
                # точка/запятая/дефис: по положению и форме
                ch = "-" if (bx1 - bx0) > 1.8 * h and by1 < crop.shape[0] * 0.8 else "."
                out.append(ch)
                confs.append(0.6)
            else:
                if glyphs is not None:
                    glyphs.append(m)
                ch, c, alt = self.char(m)
                if ch in "Pp" and h < 0.75 * hmax:
                    ch = "p"
                out.append(ch)
                confs.append(c)
            prev_r = bx1
        return "".join(out).strip(), float(np.mean(confs)) if confs else 0.0


def learn_word(engine, gray, box, vertical, truth_text):
    """Если надпись разрезалась на столько же букв, сколько в ответе (без точек и пробелов), —
    вернуть пары (признаки, буква) для дообучения."""
    glyphs = []
    engine.word(gray, box, vertical, glyphs)
    want = [c for c in truth_text if c not in " .,-"]
    if len(glyphs) != len(want):
        return []
    out = []
    for m, ch in zip(glyphs, want):
        f = features(m)
        if f is not None:
            out.append((f, MERGE.get(ch, ch)))
    return out


def save_extra(X, y, keep=60000):
    if EXTRA.exists():
        e = np.load(EXTRA, allow_pickle=False)
        X = np.concatenate([e["X"].astype(np.float32), np.array(X, np.float32)])
        y = np.concatenate([e["y"], np.array(y)])
    X, y = np.array(X)[-keep:], np.array(y)[-keep:]
    np.savez_compressed(EXTRA, X=X.astype(np.float16), y=y)
    return len(y)


# ---------- правила обозначений схем ----------

REF_PREFIX = ["DA", "DD", "VD", "VT", "VS", "HL", "SB", "SA", "KM", "KK", "KT", "QF", "FU", "XT", "XS", "XP", "BQ", "BH",
              "BR", "BP", "BK", "RK", "RP", "ZQ", "IC", "TR", "R", "C", "L", "D", "Q", "U", "K", "T", "J", "X", "F",
              "S", "M", "P", "Z"]
TO_DIGIT = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "i": "1", "J": "1", "Z": "2", "S": "5",
            "s": "5", "B": "8", "G": "6", "b": "6", "g": "9", "q": "9", "A": "4", "T": "7", "/": "1", "(": "1"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T"}
MULT = "pnuμmkKMR"


def fix_ref(t):
    """'RI2' → 'R12', 'VTI' → 'VT1', 'DD3.1' → 'DD3.1' (секция микросхемы, контакт KM1.2 — точка
    между цифрами остаётся). None, если на обозначение не похоже."""
    t = t.replace(" ", "")
    t = re.sub(r"(?<![0-9OIlZSB])\.|\.(?![0-9OIlZSB])", "", t)    # точка — только между цифрами
    if not 2 <= len(t) <= 8 or not t[0].isalpha():
        return None                                   # «277» — номинал, а не «Z77»
    up = t.upper()
    for p in REF_PREFIX:
        head = "".join(TO_LETTER.get(c, c) for c in up[:len(p)])
        if head == p and len(up) > len(p):
            tail = "".join(TO_DIGIT.get(c, c) for c in t[len(p):])
            tail = tail.replace(" ", "")
            m = re.fullmatch(r"(\d{1,4})([.]\d{1,2})?([A-Za-z])?", tail)
            if m:
                return p + m.group(1) + (m.group(2) or "") + (m.group(3) or "")
    return None


RU_UNITS = (("mkФ", "μF"), ("мкФ", "μF"), ("mk", "μ"), ("мк", "μ"), ("hФ", "nF"), ("нФ", "nF"), ("пФ", "pF"), ("mkГh", "μH"), ("мкГн", "μH"),
            ("mГh", "mH"), ("мГн", "mH"), ("kOm", "k"), ("кОм", "k"), ("MOm", "M"), ("МОм", "M"), ("Om", ""), ("Ом", ""))


def digits_fixed(t):
    """Буквы, похожие на цифры, рядом с цифрами: 22Q0 → 2200, 100 из I00, Q.Q47 → 0.047, 4J7 → 4.7."""
    t = re.sub(r"(?<=\d)J(?=\d)", ".", t)
    out = list(t)
    for i, c in enumerate(t):
        if c in "QOoIl" and ((i + 1 < len(t) and (t[i + 1].isdigit() or t[i + 1] in "QOoIl."))
                             or (i and t[i - 1].isdigit()) or (i and t[i - 1] == ".")):
            out[i] = TO_DIGIT[c]
    return "".join(out)


def fix_value(t):
    """'2,2k' '2.2K' '4k7' '100n' '47μ' '1M' '0.22' → нормализованный номинал или None."""
    t = t.replace(" ", "").replace(",", ".")
    low = t.lower()
    for ru, en in RU_UNITS:                            # сеть читает и русские единицы
        if low.endswith(ru.lower()):
            t = t[:-len(ru)] + en
            break
    t = re.sub(r"(?<=\d)PF$", "pF", t)
    t = re.sub(r"(?<=\d)NF$", "nF", t)
    t = re.sub(r"(?<=\d)E$", "", t)                     # 680E — омы
    m = re.fullmatch(r"(.+?)[xX/](\d+)[VBВ]", t)        # «0.047x400V»
    if m:
        head = fix_value(m.group(1))
        return f"{head}/{m.group(2)}V" if head else None
    if not t or len(t) > 9:
        return None
    t = re.sub(r"(?<=\d)[BВ]$", "V", t)
    t = t.replace("u", "μ").replace("U", "μ")
    head = "".join(TO_DIGIT.get(c, c) if i == 0 else c for i, c in enumerate(t))
    head = digits_fixed(head)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([pnμmkKMR])?(\d*)(F|Ω|V|W|H)?", head)
    if not m:
        m2 = re.fullmatch(r"(\d+)([pnμkKMR])(\d+)", head)        # 4k7
        if not m2:
            return None
        return f"{m2.group(1)}.{m2.group(3)}{m2.group(2).replace('K', 'k')}"
    num, mult, tail, unit = m.groups()
    if tail and mult and unit == "V":
        return f"{num}{mult}/{tail}V"                # «100n400V» — ёмкость и напряжение
    if tail and mult:
        num = f"{num}.{tail}"
    elif tail:
        return None
    mult = (mult or "").replace("K", "k").replace("R", "")
    return f"{num}{mult}{unit or ''}"


GLUE_UNITS = {"R": "kKMR", "C": "pnuμUNPMm", "L": "mnuμU"}
E24 = {10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91}


def in_e24(v):
    """Стандартный ли номинал: первые две значащие цифры из ряда E24."""
    d = re.sub(r"\D", "", v.split("/")[0]).lstrip("0")
    return bool(d) and int((d + "0")[:2]) in E24


def split_label(t):
    """Обозначение и номинал, слипшиеся в одну надпись: «C1 100n», «R210K» → ('R2', '10k', True).
    Без пробела варианты отбираем по ряду E24; третье значение — раздел однозначен. Если подходят
    несколько (R833K), берём короткое обозначение и говорим, что не уверены."""
    parts = t.split()
    if len(parts) > 1:
        ref, val = fix_ref(parts[0]), fix_value("".join(parts[1:]))
        return (ref, val, True) if ref and val else None
    t = digits_fixed(t)
    m = re.fullmatch(r"(C)(\d{1,3})(0\.\d+)", t)            # C80.47 — «C8» и «0.47»
    if m:
        return m.group(1) + m.group(2), m.group(3), True
    m = re.fullmatch(r"([RCL])(\d{2,6}[.\d]*)([A-Za-zμ])(.*)", t)
    if not m or m.group(3) not in GLUE_UNITS[m.group(1)]:
        return None
    p, digits, tail = m.group(1), m.group(2), m.group(3) + m.group(4)
    found = []
    for cut in range(1, min(4, len(digits))):
        rest = digits[cut:]
        if rest[0] not in "0." and "." not in digits[:cut]:
            val = fix_value(rest + tail)
            if val:
                found.append((p + digits[:cut], val))
    std = [f for f in found if in_e24(f[1])] or found
    return (*std[0], len(std) == 1) if std else None


PARTS = (("D", r"1N\d{3,4}\w?|HER\d{3}|FR\d{3}|UF\d{4}|SS\d{2}|BA[TV]\d+\w?|DB\d|K[ДD]\d{3}\w?|AЛ\d{3}\w?"),
         ("Q", r"[23]N\d{4}\w?|BC\d{3}\w?|BD\d{3}\w?|BF\d{3}\w?|S\d{4}|IRF\w{3,7}|KT\d{3,4}\w?"),
         ("U", r"MC\d{4,5}\w?|LM\d{3,4}\w?|NE\d{3}\w?|TL\d{3}\w?|UC\d{4}\w?|XL\d{4}|CR\d{4}\w?"),
         ("VS", r"BT[AB]\d{2}-\d{3}\w?|BT\d{3}\w*"))


def fix_part(t):
    """Название детали из известного семейства и к какому типу оно относится: ('BC847', 'Q').
    Только семейства: иначе за название принимается нечитаемый мусор."""
    t = t.replace(" ", "").upper()
    for typ, pattern in PARTS:
        if re.fullmatch(pattern, t):
            return t, typ
    return None


NET_NAMES = re.compile(r"^([+-]?\d{1,3}([.,]\d)?[VВ]|GND|0V|AGND|DGND|VCC|VDD|VEE|VSS|[+-]U\w*|L\d?|N|PE)$", re.I)


def fix_net(t):
    t = t.replace(" ", "")
    if NET_NAMES.match(t):
        return t.upper().replace("В", "V")
    return None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        n, nf = train()
        print(f"образцов {n}, шрифтов {nf}")
    elif cmd == "test":
        # отложенные образцы: другое зерно, все шрифты
        rng = random.Random(77)
        o = OCR()
        fonts = [FONTS / f for f in FONT_FILES if (FONTS / f).exists()]
        ok = tot = 0
        conf = {}
        for ch in CHARS:
            for f in fonts:
                g = _glyph_pil(ch, f, 34)
                if g is None or g.max() == 0:
                    continue
                a = _augment(g, rng)
                _, a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                p, _, _ = o.char(a)
                want = MERGE.get(ch, ch)
                tot += 1
                ok += p == want
                if p != want:
                    conf[(want, p)] = conf.get((want, p), 0) + 1
        print(f"точность по буквам: {ok / tot:.3f} ({tot})")
        print("частые путаницы:", sorted(conf.items(), key=lambda kv: -kv[1])[:12])
    else:
        print(__doc__)
