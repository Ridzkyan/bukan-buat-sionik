import os
import re
import shlex
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

IGNORED_PACKAGES = {
    "com.android.systemui",
}


def _find_adb() -> str:
    adb = shutil.which("adb")
    if adb:
        return adb
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    winget_adb = local_app / "Microsoft" / "WinGet" / "Links" / "adb.exe"
    if winget_adb.exists():
        return str(winget_adb)
    for match in (local_app / "Microsoft" / "WinGet" / "Packages").glob(
        "Google.PlatformTools*/platform-tools/adb.exe"
    ):
        return str(match)
    return "adb"


ADB_BIN = _find_adb()


def run_adb(
    args: list[str],
    target: str | None = None,
    binary: bool = False,
    timeout: int = 30,
) -> subprocess.CompletedProcess:
    cmd = [ADB_BIN]
    if target:
        cmd.extend(["-s", target])
    cmd.extend(args)
    if binary:
        return subprocess.run(cmd, capture_output=True, timeout=timeout)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ensure_connected(target: str) -> bool:
    res = run_adb(["devices"], timeout=15)
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == target:
            if parts[1] == "device":
                return True
            if parts[1] == "offline":
                run_adb(["disconnect", target], timeout=10)
    conn = run_adb(["connect", target], timeout=15)
    return "connected" in conn.stdout.lower()


def take_screenshot(target: str, out_path: str = "screen.png") -> str:
    out = Path(out_path)
    if out.exists():
        out.unlink()
    res = run_adb(["shell", "screencap", "-p", "/sdcard/screen.png"], target=target, timeout=45)
    if res.returncode != 0:
        raise RuntimeError(f"Gagal mengambil screenshot: {res.stderr.strip()}")
    pull_res = run_adb(["pull", "/sdcard/screen.png", str(out)], target=target, timeout=45)
    if pull_res.returncode != 0 or not out.exists():
        raise RuntimeError(f"Gagal menarik screenshot: {pull_res.stderr.strip()}")
    return str(out)


def dump_ui_elements(target: str) -> list[dict]:
    res = run_adb(
        ["shell", "uiautomator dump /sdcard/window_dump.xml >/dev/null && cat /sdcard/window_dump.xml"],
        target=target,
        timeout=25,
    )
    xml_data = res.stdout.strip()
    if res.returncode != 0 or "<hierarchy" not in xml_data:
        res = run_adb(
            ["shell", "uiautomator dump --compressed /sdcard/window_dump.xml >/dev/null && cat /sdcard/window_dump.xml"],
            target=target,
            timeout=25,
        )
        xml_data = res.stdout.strip()
        if res.returncode != 0 or "<hierarchy" not in xml_data:
            return []

    xml_start = xml_data.find("<?xml")
    if xml_start == -1:
        xml_start = xml_data.find("<hierarchy")
    if xml_start > 0:
        xml_data = xml_data[xml_start:]

    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError:
        return []

    elements = []
    for node in root.iter("node"):
        pkg = (node.attrib.get("package") or "").strip()
        if pkg in IGNORED_PACKAGES:
            continue

        text = (node.attrib.get("text") or "").strip()
        desc = (node.attrib.get("content-desc") or "").strip()
        bounds = node.attrib.get("bounds", "")
        clickable = node.attrib.get("clickable") == "true"
        cls = node.attrib.get("class", "")

        m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds)
        if not m:
            continue
        x1, y1, x2, y2 = map(int, m.groups())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        label = text or desc
        is_image = (
            "image" in cls.lower()
            and not label
            and (x2 - x1) >= 80
            and (y2 - y1) >= 80
            and 300 <= y1 <= 2050
        )
        is_input = "edittext" in cls.lower() or node.attrib.get("editable") == "true"
        if label or is_image or is_input:
            elements.append({
                "index": len(elements),
                "label": label or ("[INPUT]" if is_input else "[GAMBAR]"),
                "is_image": is_image,
                "is_input": is_input,
                "clickable": clickable or is_input,
                "class": cls,
                "package": pkg,
                "center": (cx, cy),
                "bounds": (x1, y1, x2, y2),
            })
    return elements


def tap(target: str, x: int, y: int) -> None:
    run_adb(["shell", "input", "tap", str(x), str(y)], target=target, timeout=15)


def swipe(target: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 400) -> None:
    run_adb(
        ["shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)],
        target=target,
        timeout=15,
    )


def scroll_down(target: str) -> None:
    swipe(target, 540, 1750, 540, 750, 450)


def scroll_up(target: str) -> None:
    swipe(target, 540, 750, 540, 1750, 450)


def _to_adb_ascii(text: str) -> str:
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.split())


def input_text(target: str, text: str) -> None:
    clean = _to_adb_ascii(text)
    if not clean:
        return
    encoded = shlex.quote(clean.replace(" ", "%s"))
    run_adb(["shell", f"input text {encoded}"], target=target, timeout=25)


def hide_keyboard_if_open(target: str) -> bool:
    res = run_adb(["shell", "dumpsys input_method"], target=target, timeout=10)
    if "mInputShown=true" in res.stdout:
        run_adb(["shell", "input", "keyevent", "4"], target=target, timeout=10)
        return True
    return False
