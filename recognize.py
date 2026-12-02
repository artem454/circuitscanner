"""Распознать схему по запросу одной командой: картинка → проект → netlist с нейросетями → короткий отчёт.

    python recognize.py <картинка или папка *_project> [--out папка] [--enhance ultrasharp|text2hd] [--json]

Картинка готовится как в приложении (core.prepare: выпрямление, чистка, сетка), потом autonet.run
(разбор, сеть символов, сеть чтения надписей). Проверенный netlist.json не затирается — тогда
черновик ложится в netlist_autonet.json. Этот же код вызывают MCP-инструмент recognize_image
и действие приложения «recognize».
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def project_of(path, out=None):
    """Папка проекта для картинки или уже готового проекта; картинку готовит, если проекта ещё нет."""
    path = Path(path).resolve()
    if path.is_dir():
        if not (path / "manifest.json").exists():
            raise ValueError(f"{path} — не проект: нет manifest.json")
        return path, False
    if path.suffix.lower() not in IMAGE_EXT:
        raise ValueError(f"{path.name}: нужна картинка ({', '.join(sorted(IMAGE_EXT))}) или папка проекта")
    if not path.exists():
        raise FileNotFoundError(path)
    project = Path(out).resolve() if out else path.with_name(path.stem + "_project")
    if (project / "manifest.json").exists() and (project / "clean.png").exists():
        return project, False
    return core.prepare(path, project), True


def summary(nl, project, secs, prepared):
    comps = nl["components"]
    return {
        "project": str(project),
        "netlist": str(project / nl.get("_file", "netlist.json")),
        "prepared": prepared,
        "seconds": round(secs, 1),
        "parts": len(comps),
        "types": dict(Counter(c["type"] for c in comps).most_common()),
        "with_ref": sum(1 for c in comps if "?" not in str(c.get("ref", "?"))),
        "with_value": sum(1 for c in comps if c.get("value")),
        "doubtful": sum(1 for c in comps if c.get("doubtful")),
        "nets": len(nl.get("nets", [])),
        "power_symbols": len(nl.get("power_symbols", [])),
        "components": [{k: c.get(k) for k in ("ref", "type", "value", "part", "doubtful") if c.get(k) not in (None, "")}
                       for c in comps],
    }


def recognize(path, out=None, enhance="", progress=None):
    """Распознать и вернуть сводку (dict). Ошибки — исключениями."""
    import autonet
    t0 = time.time()
    project, prepared = project_of(path, out)
    nl = autonet.run(project, progress=progress, enhance=enhance)
    return summary(nl, project, time.time() - t0, prepared)


def report(s):
    lines = [f"Проект: {s['project']}", f"Netlist: {s['netlist']}",
             f"Деталей {s['parts']}, цепей {s['nets']}, знаков питания {s['power_symbols']}; "
             f"обозначение прочитано у {s['with_ref']}, номинал у {s['with_value']}, сомнительных {s['doubtful']}; "
             f"{s['seconds']} с",
             "Типы: " + ", ".join(f"{k} {v}" for k, v in s["types"].items())]
    rows = [f"  {c.get('ref', '?'):<8} {c.get('type', ''):<6} {c.get('value', '')}" + ("  (?)" if c.get("doubtful") else "")
            for c in s["components"][:80]]
    if len(s["components"]) > 80:
        rows.append(f"  … ещё {len(s['components']) - 80}")
    return "\n".join(lines + rows + ["Это черновик распознавания: сверяйте по картинке."])


def main():
    ap = argparse.ArgumentParser(description="Распознать схему: картинка → netlist")
    ap.add_argument("path", help="картинка схемы или папка *_project")
    ap.add_argument("--out", help="папка проекта (по умолчанию <имя>_project рядом с картинкой)")
    ap.add_argument("--enhance", default="", help="улучшение chaiNNer: ultrasharp или text2hd (по умолчанию нет)")
    ap.add_argument("--json", action="store_true", help="вывести сводку в JSON")
    a = ap.parse_args()
    s = recognize(a.path, a.out, a.enhance, progress=None if a.json else lambda m: print("…", m, flush=True))
    print(json.dumps(s, ensure_ascii=False, indent=1) if a.json else report(s))


if __name__ == "__main__":
    main()
