"""Дообучение нейросетей на проверенных листах — с проверкой и откатом.

Две сети: символов (тип детали по вырезу с окружением, learned/sym_net.npz) и надписей
(читает обозначение или номинал целиком, learned/ocr_net.npz).

    python neural_train.py train [sym|ocr|all] [эпох] — собрать примеры с проверенных листов, обучить на
                                            видеокарте, сравнить со стоящими сетями на тестовых листах и
                                            поставить каждую, только если с ней стало лучше (старая — в learned/backup)
    python neural_train.py web [папка]    — самоподпись символов на новых схемах из интернета (без проверенного
                                            ответа: только однозначные пары «обозначение — символ»)
    python neural_train.py status         — какие сети стоят, история попыток
    python neural_train.py rollback       — вернуть сети, стоявшие до последнего дообучения
    python neural_train.py eval [символы.npz] [надписи.npz] — замер на тестовых листах (для отладки)

Учебные листы — learn.registered() (их подтверждают кнопкой «Лист проверен»); тестовые
(learn.test_sheets()) в обучение не попадают никогда, по ним только решают, ставить ли сеть.
Обучение идёт в отдельном Python с torch (venv312 или Python chaiNNer), сканеру torch не нужен.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SYM = HERE / "опыты" / "sym_net"
OCRD = HERE / "опыты" / "ocr_net"
LEARNED = HERE / "learned"
BACKUP = LEARNED / "backup"
WORK = LEARNED / "neural_work"
HISTORY = LEARNED / "neural_history.jsonl"
LOCK = LEARNED / "neural_train.lock"
DATA = Path(os.environ.get("SCANNER_SYM_DATA") or Path.home() / "scanner_sym" / "data")
WEB = Path(os.environ.get("SCANNER_WEB_DIR") or Path.home() / "Downloads" / "схемы_импульсные")   # опыты/схемы_500/download.py
WEB_DONE = DATA / "web_done.json"
WEB_DATA = DATA.parent / "web_data"   # самоподпись со схем из интернета — отдельно: в обучение по умолчанию не идёт
OCR_REAL = Path(os.environ.get("SCANNER_OCR_DATA") or Path.home() / "scanner_ocr" / "neural_real")
TORCH_PYTHONS = [os.environ.get("SCANNER_TORCH_PYTHON") or "",
                 str(Path.home() / "scanner_yolo" / "venv312" / "Scripts" / "python.exe"),
                 str(Path.home() / "chaiNNer" / "python" / "python" / "python.exe")]
NETS = {
    "sym": dict(title="сеть символов", file=LEARNED / "sym_net.npz", env="SCANNER_SYM_NET", dir=SYM,
                train="train_sym.py", export="export_sym.py", epochs=30),
    "ocr": dict(title="сеть надписей", file=LEARNED / "ocr_net.npz", env="SCANNER_OCR_NET", dir=OCRD,
                train="train_ocr.py", export="export.py", epochs=30),
}
NET = NETS["sym"]["file"]
MIN_GAIN = 3.0           # насколько должен вырасти итог на тесте, чтобы новую сеть поставили
MIN_OCR_LABELS = 50      # меньше настоящих надписей — сеть надписей не переучиваем
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def say(*a):
    print(*a, flush=True)


def torch_python():
    for py in TORCH_PYTHONS:
        if py and Path(py).exists():
            r = subprocess.run([py, "-c", "import torch;print(torch.cuda.is_available())"], capture_output=True,
                               text=True, creationflags=NO_WINDOW)
            if r.returncode == 0:
                return py, r.stdout.strip() == "True"
    raise RuntimeError("не найден Python с torch: укажите его в переменной SCANNER_TORCH_PYTHON")


def sheets_for_training():
    """Проверенные учебные листы с netlist и чистой картинкой; тестовые исключены."""
    import core
    import learn
    tests = {str(Path(t).resolve()) for t in learn.test_sheets()}
    out = []
    for p in map(Path, learn.registered()):
        nl_file = p / "netlist.json"
        if str(p.resolve()) in tests or not nl_file.exists() or not (p / "clean.png").exists():
            continue
        if learn.truth_from_netlist(core.load_json(nl_file)):
            out.append(p)
    return out


# ---------- примеры символов ----------

def _covered(p, nl_time):
    """Файл примеров, уже сделанный с этого листа раньше (make_sym / add_real), если он не старше netlist."""
    for f in (DATA / f"r_real_{p.name[:10]}.npz", DATA / f"h_real_{p.name[:2]}.npz"):
        if f.exists() and (f.name.startswith("r_") or p.parent.name == "схемы_на_проверку"):
            return f, f.stat().st_mtime >= nl_time
    return None, False


def _sheet(path):
    sys.path.insert(0, str(SYM))
    import add_real
    import make_sym as M
    import core
    import learn
    M.OUT = DATA
    p = Path(path)
    nl = core.load_json(p / "netlist.json")
    g = core.imread(p / "clean.png")[:, :, 0]
    res = M.parse(g)
    types = dict(learn.TYPE_MAP)
    types.update(add_real.EXTRA)
    boxes = []
    for c in nl["components"]:
        t = c.get("type", "")
        cls = add_real.PART_OF.get(t) or types.get(t)
        for b in (c.get("section_boxes") or {"": c.get("box")}).values():
            if b and cls:
                boxes.append((b, cls, t in add_real.PART_OF))
    for s in nl.get("power_symbols", []):
        boxes.append((s["box"], "GND" if s.get("type") == "GND" else "PORT", False))
    pins = M.pins_count(res)
    C, T, Y = [], [], []
    for sy in res["symbols"]:
        cls = add_real.truth_cls(res, boxes, sy)
        cls = M.MERGE.get(cls, cls)
        if cls in M.IDX:
            C.append(M.crop(g, sy["box"]))
            T.append(M.table(res, sy, pins.get(sy["id"], 0)))
            Y.append(M.IDX[cls])
    src = "dev" if p.name.startswith(M.DEV) else "real"
    M.save(f"v_{p.name[:10]}_{hashlib.md5(str(p).encode()).hexdigest()[:6]}", C, T, Y, src)
    return len(Y)


def collect_sym():
    """Примеры символов со всех проверенных учебных листов: новые и исправленные после прошлого раза."""
    from concurrent.futures import ProcessPoolExecutor
    DATA.mkdir(parents=True, exist_ok=True)
    if not (DATA / "classes.json").exists():
        sys.path.insert(0, str(SYM))
        import make_sym
        (DATA / "classes.json").write_text(json.dumps(make_sym.CLASSES), encoding="utf-8")
    todo, kept = [], 0
    for p in sheets_for_training():
        nl_file = p / "netlist.json"
        old, fresh = _covered(p, nl_file.stat().st_mtime)
        mine = list(DATA.glob(f"v_{p.name[:10]}_{hashlib.md5(str(p).encode()).hexdigest()[:6]}.npz"))
        if fresh or (mine and mine[0].stat().st_mtime >= nl_file.stat().st_mtime):
            kept += 1
            continue
        if old:                                  # лист исправили после прошлых примеров — старые в сторону
            (DATA / "old").mkdir(exist_ok=True)
            old.replace(DATA / "old" / old.name)
        todo.append(str(p))
    n = 0
    if todo:
        with ProcessPoolExecutor(min(6, len(todo))) as pool:
            for k in pool.map(_sheet, todo):
                n += k
    say(f"   символы: листов новых или исправленных {len(todo)} (примеров {n}), без изменений {kept}")
    return len(todo)


# ---------- самоподпись на схемах из интернета ----------

def _dhash(g):
    import cv2
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (s[:, 1:] > s[:, :-1]).ravel()), 2)


def _web_one(a):
    path, clean_path = a
    sys.path.insert(0, str(SYM))
    import make_sym as M
    import core
    M.OUT = WEB_DATA
    try:
        img = core.imread(path)
        if img is None:
            return 0
        core.imwrite(clean_path, core.clean(img))
        M.do_self(str(clean_path))
        out = WEB_DATA / f"p_{abs(hash(str(Path(clean_path)))) % 10 ** 10}.npz"   # имя, под которым do_self сохранил
        return balance(out) if out.exists() else 0
    except Exception as e:
        print("схема", Path(path).name, e, flush=True)
        return 0


def balance(path, seed=0):
    """Обломков («не деталь») со схемы — не больше половины числа деталей: иначе их на порядок больше
    и сеть начинает отбрасывать настоящие детали (2 декабря: 65 тыс. обломков на 4 тыс. деталей)."""
    import numpy as np
    d = dict(np.load(path))
    y = d["y"]
    junk, parts = np.nonzero(y == 0)[0], np.nonzero(y != 0)[0]
    cap = max(len(parts) // 2, 3)
    if len(junk) > cap:
        keep = np.sort(np.concatenate([parts, np.random.default_rng(seed).choice(junk, cap, replace=False)]))
        d = {k: (v[keep] if k in ("c", "t", "y") else v) for k, v in d.items()}
        tmp = Path(path).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **d)
        os.replace(tmp, path)
    return len(d["y"])


def collect_web(folder=WEB):
    """Примеры символов с ещё не использованных картинок папки: уверенные пары «обозначение — символ»
    (reflabels) и явные обломки. Картинки тестовых листов и уже разобранные схемы пропускаются."""
    from concurrent.futures import ProcessPoolExecutor
    import core
    import learn
    folder = Path(folder)
    if not folder.exists():
        return 0
    done = set(json.loads(WEB_DONE.read_text(encoding="utf-8"))) if WEB_DONE.exists() else set()
    used = {p.name for p in (Path.home() / "Downloads" / "схемы_импульсные_проекты").glob("*")}   # прежние 500 проектов
    tests = []
    for t in map(Path, learn.test_sheets()):
        for name in ("source.png", "original.png"):
            img = core.imread(t / name) if (t / name).exists() else None
            if img is not None:
                tests.append(_dhash(img[:, :, 0] if img.ndim == 3 else img))
    todo, skipped = [], 0
    for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")):
        if p.name in done or p.stem in used:
            continue
        img = core.imread(p)
        if img is None or any(bin(_dhash(img[:, :, 0] if img.ndim == 3 else img) ^ h).count("1") <= 8 for h in tests):
            skipped += 1                                 # тестовый лист в обучение не попадает
            done.add(p.name)
            continue
        todo.append(p)
    n = 0
    if todo:
        clean_dir = DATA.parent / "web_clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        WEB_DATA.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(6 if os.environ.get("SCANNER_GPU") == "1" else 8) as pool:
            for i, (p, k) in enumerate(zip(todo, pool.map(_web_one, [(str(p), str(clean_dir / p.name)) for p in todo]))):
                n += k
                done.add(p.name)                         # список готовых — после каждой схемы, прерывание не теряет работу
                WEB_DONE.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
                if (i + 1) % 20 == 0:
                    say(f"   схемы из интернета: {i + 1}/{len(todo)}, примеров {n}")
    say(f"   схемы из интернета: новых {len(todo)} (примеров символов {n}), похожих на тестовые пропущено {skipped}")
    return len(todo)


def web_gpu(folder=WEB):
    """collect_web в питоне с PyTorch: свёртки сетей считает видеокарта (SCANNER_GPU=1), вдвое быстрее."""
    try:
        py, cuda = torch_python()
    except RuntimeError:
        py, cuda = None, False
    if not cuda:
        return collect_web(folder)
    env = dict(os.environ, SCANNER_GPU="1", PYTHONIOENCODING="utf-8")
    subprocess.run([py, str(Path(__file__)), "web", str(folder)], env=env, cwd=str(HERE), creationflags=NO_WINDOW)


# ---------- примеры надписей ----------

def _labels(path):
    sys.path.insert(0, str(OCRD))
    import make_real
    make_real.OUT = OCR_REAL
    return make_real.one((path, False))


def collect_ocr():
    """Настоящие надписи с известным текстом со всех проверенных учебных листов (каждый раз заново)."""
    from concurrent.futures import ProcessPoolExecutor
    if OCR_REAL.exists():
        shutil.rmtree(OCR_REAL)
    OCR_REAL.mkdir(parents=True)
    S = [str(p) for p in sheets_for_training()]
    with ProcessPoolExecutor(min(6, max(1, len(S)))) as pool:
        rows = [x for r in pool.map(_labels, S) for x in r]
    (OCR_REAL / "labels.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    say(f"   надписи: листов {len(S)}, надписей с известным текстом {len(rows)}")
    return len(rows)


# ---------- оценка на тестовых листах ----------

def _eval_one(path):
    sys.path.insert(0, str(HERE / "опыты"))
    import enhance_eval
    return enhance_eval.one((path, True, "как есть", ""))


def evaluate(nets=None):
    """Итог сканера на тестовых листах с данными сетями {"sym": путь, "ocr": путь}; по умолчанию — стоящие.
    В отдельном процессе, чтобы сети не перепутать."""
    nets = dict({k: n["file"] for k, n in NETS.items()}, **(nets or {}))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **{NETS[k]["env"]: str(v) for k, v in nets.items()})
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "eval", "--json"], cwd=HERE, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError("замер не удался:\n" + r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def _evaluate_here():
    from concurrent.futures import ProcessPoolExecutor
    import core
    import learn
    S = [str(p) for p in learn.test_sheets()
         if (Path(p) / "clean.png").exists() and learn.truth_from_netlist(core.load_json(Path(p) / "netlist.json") or {})]
    with ProcessPoolExecutor(min(6, len(S))) as pool:
        R = list(pool.map(_eval_one, S))
    tot = {f: sum(r[f] for r in R) for f in ("n", "found", "extra", "type", "ref", "ref_n", "val", "val_n")}
    tot["f1"] = round(sum(r["f1"] for r in R) / len(R), 4)
    tot["sheets"] = len(R)
    tot["score"] = round(tot["found"] + tot["type"] - tot["extra"] + tot["ref"] + tot["val"] + 100 * tot["f1"], 1)
    return tot


def show(m):
    return (f"найдено {m['found']}/{m['n']}, тип верен {m['type']}, ложных {m['extra']}"
            + (f", обозначений {m['ref']}/{m['ref_n']}, номиналов {m['val']}/{m['val_n']}" if "ref_n" in m else "")
            + f", связи F1 {m['f1']:.3f} (итог {m['score']:.1f}, листов {m['sheets']})")


def better(new, old):
    """Новая лучше: итог вырос не меньше чем на MIN_GAIN и ничего заметно не просело."""
    return (new["score"] - old["score"] >= MIN_GAIN and new["found"] >= old["found"] - 2
            and new["f1"] >= old["f1"] - 0.005 and new["ref"] + new["val"] >= old["ref"] + old["val"] - 2)


# ---------- обучение, установка, откат ----------

def history(row):
    LEARNED.mkdir(exist_ok=True)
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(t=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **row), ensure_ascii=False) + "\n")


def lock():
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text())
            alive = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True,
                                   creationflags=NO_WINDOW).stdout.count(str(pid)) if os.name == "nt" else 0
        except Exception:
            alive = 0
        if alive:
            raise RuntimeError("дообучение нейросетей уже идёт")
    LEARNED.mkdir(exist_ok=True)
    LOCK.write_text(str(os.getpid()))


def train(which="all", epochs=None):
    lock()
    try:
        return _train(["sym", "ocr"] if which == "all" else [which], epochs)
    finally:
        LOCK.unlink(missing_ok=True)


def fit(key, py, epochs, env):
    """Обучить одну сеть и выгрузить её в npz для сканера; вернуть путь к кандидату."""
    n = NETS[key]
    best, cand = WORK / f"{key}_best.pt", WORK / f"{key}_new.npz"
    best.unlink(missing_ok=True)
    env = dict(env, SYM_BEST=str(best), OCR_BEST=str(best))
    with subprocess.Popen([py, str(n["dir"] / n["train"]), str(epochs)], cwd=n["dir"], env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          creationflags=NO_WINDOW) as p:
        for line in p.stdout:
            if line.startswith(("эпоха", "лучшая", "настоящих")) or "Error" in line:
                say("   " + line.rstrip())
    if p.returncode or not best.exists():
        raise RuntimeError(f"{n['title']}: обучение не удалось (см. строки выше)")
    r = subprocess.run([py, str(n["dir"] / n["export"]), str(best), str(cand)], cwd=n["dir"], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(f"{n['title']}: не удалось сохранить сеть:\n" + r.stderr[-2000:])
    return cand


def _train(keys, epochs):
    t0 = time.time()
    py, cuda = torch_python()
    WORK.mkdir(parents=True, exist_ok=True)
    say("1/4 примеры с проверенных листов…")
    changed = collect_sym() if "sym" in keys else None
    # схемы из интернета (web_gpu) в обучение не подмешиваются: 2 декабря на 789 схемах сеть символов
    # стала хуже на тесте (ложных 74 → 87…95) — разметка без проверенного ответа слишком шумная
    if "ocr" in keys and collect_ocr() < MIN_OCR_LABELS:
        say(f"   надписей меньше {MIN_OCR_LABELS} — сеть надписей не переучиваю")
        keys = [k for k in keys if k != "ocr"]
    env = dict(os.environ, SYM_DATA=str(DATA), OCR_REAL=str(OCR_REAL), PYTHONIOENCODING="utf-8")
    cands = {}
    for k in keys:
        e = epochs or NETS[k]["epochs"]
        say(f"2/4 обучение: {NETS[k]['title']}, {e} эпох на {'видеокарте' if cuda else 'процессоре (медленно)'}…")
        cands[k] = fit(k, py, e, env)
    say("3/4 замер на тестовых листах: стоящие сети и новые…")
    cur = evaluate()
    say("   стоящие: " + show(cur))
    chosen, best_m, tried = {}, cur, {}
    for k in keys:
        m = evaluate(dict(chosen, **{k: cands[k]}))
        tried[k] = m
        ok = better(m, best_m)
        say(f"   новая {NETS[k]['title']}: " + show(m) + (" — лучше" if ok else " — не лучше"))
        if ok:
            chosen[k], best_m = cands[k], m
    row = dict(nets=keys, sheets_changed=changed, old=cur, tried=tried, new=best_m, installed=sorted(chosen),
               backups={}, minutes=round((time.time() - t0) / 60, 1))
    for k, cand in chosen.items():
        b = install(k, cand)
        row["backups"][k] = b and b.name
    if chosen:
        say(f"4/4 поставлено: {', '.join(NETS[k]['title'] for k in chosen)}; итог {best_m['score'] - cur['score']:+.1f}. "
            f"Прежние — в learned/backup")
    else:
        say("4/4 ничего не поставлено: на тесте не лучше; работают прежние сети")
    history(row)
    return row


def install(key, cand):
    """Поставить сеть; прежнюю — в learned/backup с датой."""
    net, backup = NETS[key]["file"], None
    if net.exists():
        BACKUP.mkdir(parents=True, exist_ok=True)
        backup = BACKUP / f"{net.stem}_{datetime.now():%Y%m%d_%H%M%S}.npz"
        shutil.copyfile(net, backup)
    tmp = net.with_suffix(".tmp.npz")
    shutil.copyfile(cand, tmp)
    os.replace(tmp, net)
    return backup


def _rows():
    return [json.loads(x) for x in HISTORY.read_text(encoding="utf-8").splitlines() if x.strip()] if HISTORY.exists() else []


def rollback():
    """Вернуть сети, стоявшие до последнего дообучения, которое что-то поставило (и ещё не откатано)."""
    rows = _rows()
    undone = {r["undo"] for r in rows if "undo" in r}
    last = next((r for r in reversed(rows) if (r.get("backups") or r.get("backup")) and r["t"] not in undone), None)
    if not last:
        say("откатывать нечего")
        return
    backups = last.get("backups") or {"sym": last["backup"]}      # старая запись: только сеть символов
    for k, name in backups.items():
        prev, net = BACKUP / name, NETS[k]["file"]
        if not prev.exists():
            say(f"нет резервной копии {name}")
            continue
        if net.exists():
            shutil.copyfile(net, BACKUP / f"rolled_back_{net.stem}_{datetime.now():%Y%m%d_%H%M%S}.npz")
        tmp = net.with_suffix(".tmp.npz")
        shutil.copyfile(prev, tmp)
        os.replace(tmp, net)
        say(f"{NETS[k]['title']}: возвращена {name}")
    history(dict(undo=last["t"], restored=backups))


def status():
    for n in NETS.values():
        f = n["file"]
        say(f"{n['title']}: {f.name} от {datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M}" if f.exists()
            else f"{n['title']}: нет")
    say(f"резервных копий: {len(list(BACKUP.glob('*_net_*.npz'))) if BACKUP.exists() else 0}")
    for r in _rows()[-6:]:
        if "undo" in r or "rollback" in r:
            say(f"{r['t']}: откат")
        else:
            got = r.get("installed")
            got = ", ".join(NETS[k]["title"] for k in got) if isinstance(got, list) else ("сеть символов" if got else "")
            say(f"{r['t']}: {'поставлено: ' + got if got else 'ничего не поставлено'}; итог — {show(r['new'])}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "train":
        args = sys.argv[2:]
        which = next((a for a in args if a in ("sym", "ocr", "all")), "all")
        num = next((int(a) for a in args if a.isdigit()), None)
        try:
            train(which, num)
        except RuntimeError as e:
            say(f"Дообучение нейросетей: {e}")
            sys.exit(1)
    elif cmd == "eval":
        files = [a for a in sys.argv[2:] if a.endswith(".npz")]
        for k, f in zip(("sym", "ocr"), files):
            os.environ[NETS[k]["env"]] = str(Path(f).resolve())
        m = _evaluate_here()
        say(json.dumps(m) if "--json" in sys.argv else show(m))
    elif cmd == "web":
        collect_web(sys.argv[2] if len(sys.argv) > 2 else WEB)
    elif cmd == "rollback":
        rollback()
    else:
        status()
