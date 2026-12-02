"""Дообучение нейросети символов на проверенных листах — с проверкой и откатом.

    python neural_train.py train [эпох]   — собрать примеры с проверенных листов, обучить на видеокарте,
                                            сравнить со старой сетью на тестовых листах и поставить,
                                            только если стало лучше (старая — в learned/backup)
    python neural_train.py status         — какая сеть стоит, история попыток
    python neural_train.py rollback       — вернуть предыдущую сеть
    python neural_train.py eval [сеть.npz] — замер на тестовых листах (для отладки)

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
LEARNED = HERE / "learned"
NET = LEARNED / "sym_net.npz"
BACKUP = LEARNED / "backup"
WORK = LEARNED / "neural_work"
HISTORY = LEARNED / "neural_history.jsonl"
LOCK = LEARNED / "neural_train.lock"
DATA = Path(os.environ.get("SCANNER_SYM_DATA") or Path.home() / "scanner_sym" / "data")
TORCH_PYTHONS = [os.environ.get("SCANNER_TORCH_PYTHON") or "",
                 str(Path.home() / "scanner_yolo" / "venv312" / "Scripts" / "python.exe"),
                 str(Path.home() / "chaiNNer" / "python" / "python" / "python.exe")]
EPOCHS = 30
MIN_GAIN = 3.0           # насколько должен вырасти итог на тесте, чтобы новую сеть поставили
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


# ---------- примеры с проверенных листов ----------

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


def collect():
    """Примеры символов со всех проверенных учебных листов: новые и исправленные после прошлого раза."""
    from concurrent.futures import ProcessPoolExecutor
    import core
    import learn
    DATA.mkdir(parents=True, exist_ok=True)
    if not (DATA / "classes.json").exists():
        sys.path.insert(0, str(SYM))
        import make_sym
        (DATA / "classes.json").write_text(json.dumps(make_sym.CLASSES), encoding="utf-8")
    tests = {str(Path(t).resolve()) for t in learn.test_sheets()}
    todo, kept = [], 0
    for p in map(Path, learn.registered()):
        nl_file = p / "netlist.json"
        if str(p.resolve()) in tests or not nl_file.exists() or not (p / "clean.png").exists():
            continue
        if not learn.truth_from_netlist(core.load_json(nl_file)):
            continue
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
    say(f"проверенных листов: новых или исправленных {len(todo)} (примеров {n}), без изменений {kept}")
    return len(todo)


# ---------- оценка на тестовых листах ----------

def _eval_one(path):
    sys.path.insert(0, str(HERE / "опыты"))
    import enhance_eval
    return enhance_eval.one((path, True, "как есть", ""))


def evaluate(net=None):
    """Итог сканера на тестовых листах с данной сетью (в отдельном процессе, чтобы сеть не перепутать)."""
    env = dict(os.environ, SCANNER_SYM_NET=str(net or NET), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "eval", str(net or NET), "--json"], cwd=HERE, env=env,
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
    tot = {f: sum(r[f] for r in R) for f in ("n", "found", "extra", "type", "ref", "val")}
    tot["f1"] = round(sum(r["f1"] for r in R) / len(R), 4)
    tot["sheets"] = len(R)
    tot["score"] = tot["found"] + tot["type"] - tot["extra"] + 100 * tot["f1"]
    return tot


def show(m):
    return (f"найдено {m['found']}/{m['n']}, тип верен {m['type']}, ложных {m['extra']}, "
            f"связи F1 {m['f1']:.3f} (итог {m['score']:.1f}, листов {m['sheets']})")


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
            raise RuntimeError("дообучение нейросети уже идёт")
    LEARNED.mkdir(exist_ok=True)
    LOCK.write_text(str(os.getpid()))


def train(epochs=EPOCHS):
    lock()
    try:
        return _train(epochs)
    finally:
        LOCK.unlink(missing_ok=True)


def _train(epochs):
    t0 = time.time()
    py, cuda = torch_python()
    say("1/4 примеры с проверенных листов…")
    changed = collect()
    WORK.mkdir(parents=True, exist_ok=True)
    best, cand = WORK / "best.pt", WORK / "sym_net_new.npz"
    say(f"2/4 обучение сети символов: {epochs} эпох на {'видеокарте' if cuda else 'процессоре (медленно)'}…")
    env = dict(os.environ, SYM_DATA=str(DATA), SYM_BEST=str(best), PYTHONIOENCODING="utf-8")
    with subprocess.Popen([py, str(SYM / "train_sym.py"), str(epochs)], cwd=SYM, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          creationflags=NO_WINDOW) as p:
        for line in p.stdout:
            if line.startswith("эпоха") or line.startswith("лучшая") or "Error" in line:
                say("   " + line.rstrip())
    if p.returncode or not best.exists():
        raise RuntimeError("обучение не удалось (см. строки выше)")
    r = subprocess.run([py, str(SYM / "export_sym.py"), str(best), str(cand)], cwd=SYM, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError("не удалось сохранить сеть:\n" + r.stderr[-2000:])
    say("3/4 замер на тестовых листах: стоящая сеть и новая…")
    old = evaluate(NET) if NET.exists() else None
    new = evaluate(cand)
    if old:
        say("   стоящая: " + show(old))
    say("   новая:   " + show(new))
    gain = new["score"] - (old["score"] if old else -1e9)
    ok = gain >= MIN_GAIN and (not old or (new["found"] >= old["found"] - 2 and new["f1"] >= old["f1"] - 0.005))
    row = dict(epochs=epochs, sheets_changed=changed, old=old, new=new, installed=ok, minutes=round((time.time() - t0) / 60, 1))
    if ok:
        backup = install(cand)
        row["backup"] = backup and backup.name
        say(f"4/4 новая сеть поставлена: итог {gain:+.1f}. Прежняя сохранена: learned/backup/{row['backup']}")
    else:
        say(f"4/4 новая сеть НЕ поставлена: на тесте не лучше (итог {gain:+.1f}); работает прежняя")
    history(row)
    return row


def install(cand):
    """Поставить сеть; прежнюю — в learned/backup с датой."""
    backup = None
    if NET.exists():
        BACKUP.mkdir(parents=True, exist_ok=True)
        backup = BACKUP / f"sym_net_{datetime.now():%Y%m%d_%H%M%S}.npz"
        shutil.copyfile(NET, backup)
    tmp = NET.with_suffix(".tmp.npz")
    shutil.copyfile(cand, tmp)
    os.replace(tmp, NET)
    return backup


def rollback():
    olds = sorted(BACKUP.glob("sym_net_*.npz")) if BACKUP.exists() else []
    if not olds:
        say("резервных копий нет — откатывать нечего")
        return
    prev = olds[-1]
    if NET.exists():
        shutil.copyfile(NET, BACKUP / f"rolled_back_{datetime.now():%Y%m%d_%H%M%S}.npz")
    tmp = NET.with_suffix(".tmp.npz")
    shutil.copyfile(prev, tmp)
    os.replace(tmp, NET)
    prev.unlink()
    history(dict(rollback=prev.name))
    say(f"возвращена сеть {prev.name}")


def status():
    say(f"сеть символов: {NET} ({datetime.fromtimestamp(NET.stat().st_mtime):%Y-%m-%d %H:%M})" if NET.exists() else "сети символов нет")
    say(f"резервных копий: {len(list(BACKUP.glob('sym_net_*.npz'))) if BACKUP.exists() else 0}; данные: {DATA}")
    rows = [json.loads(x) for x in HISTORY.read_text(encoding="utf-8").splitlines() if x.strip()] if HISTORY.exists() else []
    for r in rows[-5:]:
        if "rollback" in r:
            say(f"{r['t']}: откат к {r['rollback']}")
        else:
            say(f"{r['t']}: {'поставлена' if r['installed'] else 'не поставлена'}; новая — {show(r['new'])}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "train":
        try:
            train(int(sys.argv[2]) if len(sys.argv) > 2 else EPOCHS)
        except RuntimeError as e:
            say(f"Дообучение нейросети: {e}")
            sys.exit(1)
    elif cmd == "eval":
        if len(sys.argv) > 2 and sys.argv[2] != "--json":
            os.environ["SCANNER_SYM_NET"] = str(Path(sys.argv[2]).resolve())
        m = _evaluate_here()
        say(json.dumps(m) if "--json" in sys.argv else show(m))
    elif cmd == "rollback":
        rollback()
    else:
        status()
