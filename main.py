from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from adb_helper import (
    dump_ui_elements,
    ensure_connected,
    hide_keyboard_if_open,
    input_text,
    scroll_down,
    scroll_up,
    take_screenshot,
    tap,
)
from ai_solver import (
    format_quota_report,
    solve_batch_gemini,
    solve_batch_groq,
    solve_essay_batch_gemini,
    solve_essay_batch_groq,
    solve_full_json_gemini,
    solve_with_gemini,
    solve_with_groq,
)

load_dotenv()
ADB_TARGET = os.getenv("ADB_TARGET", "100.68.165.30:5555")
TARGET_PACKAGE = os.getenv("TARGET_PACKAGE", "").strip()

IGNORED_NON_QUIZ_PACKAGES = {
    "com.android.systemui",
    "com.miui.home",
    "com.android.launcher",
    "com.android.launcher3",
    "com.termux",
    "com.tailscale.ipn",
    "com.android.settings",
    "com.whatsapp",
    "com.google.android.inputmethod.latin",
}

_TIMER_NOISE_RE = re.compile(
    r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d+(?:[.,]\d+)?\s*(?:kb/s|kb/d|mb/s|%|menit|detik|jam)\b",
    re.IGNORECASE,
)

_UI_BOILERPLATE = {
    "soal saat ini",
    "ditandai ragu",
    "soal sudah dijawab",
    "belum dijawab",
    "waktu pengerjaan",
    "kembali",
    "tandai ragu",
    "lanjut",
}

app = FastAPI(title="Sionik AI Solver")


def _dominant_package(elements: list[dict]) -> str:
    counts: dict[str, int] = {}
    for e in elements:
        pkg = e.get("package", "")
        if pkg:
            counts[pkg] = counts.get(pkg, 0) + 1
    return max(counts, key=counts.get) if counts else ""


def _is_screen_worth_solving(elements: list[dict]) -> tuple[bool, str]:
    if not elements:
        return False, "Layar kosong / gagal dump UI"
    pkg = _dominant_package(elements)
    if TARGET_PACKAGE and pkg and pkg != TARGET_PACKAGE:
        return False, f"Bukan paket target ({pkg})"
    if pkg in IGNORED_NON_QUIZ_PACKAGES:
        return False, f"Mengabaikan aplikasi non-kuis ({pkg})"

    labels = [e["label"] for e in elements if e["label"]]
    total_chars = sum(len(x) for x in labels)
    has_clickable = any(e["clickable"] for e in elements)
    if len(labels) < 2 or (total_chars < 12 and not has_clickable):
        return False, "Teks layar terlalu sedikit"
    return True, pkg


def _screen_fingerprint(elements: list[dict]) -> str:
    parts = []
    for e in elements:
        cleaned = _TIMER_NOISE_RE.sub("", e["label"]).strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if cleaned:
            parts.append(cleaned)
    return hashlib.md5("\n".join(parts).encode("utf-8")).hexdigest()


def _grid_number_indices(elements: list[dict]) -> set[int]:
    """Deteksi barisan nomor soal berurutan (mis. 1..60) agar tidak dikirim ke AI."""
    grid_indices: set[int] = set()
    run: list[int] = []
    for e in elements:
        lbl = e["label"].strip()
        if lbl.isdigit() and len(lbl) <= 3:
            run.append(e["index"])
        else:
            if len(run) >= 10:
                grid_indices.update(run)
            run = []
    if len(run) >= 10:
        grid_indices.update(run)
    return grid_indices


def _format_ui_for_ai(elements: list[dict]) -> str:
    grid_indices = _grid_number_indices(elements)
    lines = []
    last_label = None
    for e in elements:
        if e["index"] in grid_indices:
            continue
        label = " ".join(e["label"].split())
        if not label or label == last_label:
            continue
        low = label.lower()
        if low in _UI_BOILERPLATE:
            continue
        if not e["clickable"] and _TIMER_NOISE_RE.search(low) and len(label) <= 25:
            continue
        last_label = label
        tag = " (clickable)" if e["clickable"] else ""
        lines.append(f"[{e['index']}] {label}{tag}")
    return "\n".join(lines)


def _norm(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _find_best_tap_element(
    elements: list[dict], tap_index: int | None, tap_target: str
) -> dict | None:
    target = _norm(tap_target)

    if isinstance(tap_index, int) and 0 <= tap_index < len(elements):
        cand = elements[tap_index]
        cand_norm = _norm(cand["label"])
        if not target or target in cand_norm or cand_norm in target:
            return cand

    if not target:
        return None

    clickable = [e for e in elements if e["clickable"]]
    for pool in (clickable, elements):
        for e in pool:
            if _norm(e["label"]) == target:
                return e
        for e in pool:
            if target in _norm(e["label"]):
                return e
    return None


def _try_screenshot() -> str | None:
    try:
        return take_screenshot(ADB_TARGET)
    except Exception as e:
        print(f"  [Info: Screenshot dilewati ({e})]")
        return None


def solve_current_screen(
    provider: str = "gemini",
    auto_tap: bool = False,
    elements: list[dict] | None = None,
    force_screenshot: bool = False,
) -> dict:
    if elements is None:
        if not ensure_connected(ADB_TARGET):
            raise RuntimeError(f"Tidak bisa terhubung ke HP ({ADB_TARGET})")
        elements = dump_ui_elements(ADB_TARGET)

    ui_text = _format_ui_for_ai(elements)
    has_img_marker = any(e.get("is_image") for e in elements) or not ui_text.strip()

    if provider == "groq" and ui_text.strip():
        try:
            result = solve_with_groq(ui_text)
            if result.get("needs_image"):
                print("  [Soal butuh gambar, lanjut ke Gemini Vision + screenshot...]")
                img_path = _try_screenshot()
                if img_path:
                    result = solve_with_gemini(ui_text, img_path)
        except Exception as e:
            print(f"  [Groq gagal, fallback ke Gemini: {e}]")
            result = solve_with_gemini(ui_text, _try_screenshot())
    else:
        img_path = _try_screenshot() if (force_screenshot or has_img_marker) else None
        try:
            result = solve_with_gemini(ui_text, img_path)
            if result.get("needs_image") and not img_path:
                print("  [Soal butuh gambar, ambil screenshot untuk Gemini Vision...]")
                img_path = _try_screenshot()
                if img_path:
                    result = solve_with_gemini(ui_text, img_path)
        except Exception as e:
            if ui_text.strip():
                print(f"  [Gemini gagal/limit, fallback ke Groq: {e}]")
                result = solve_with_groq(ui_text)
            else:
                raise

    if auto_tap and result.get("is_question", True):
        target_el = _find_best_tap_element(
            elements, result.get("tap_index"), result.get("tap_target", "")
        )
        if target_el:
            cx, cy = target_el["center"]
            tap(ADB_TARGET, cx, cy)
            result["tapped"] = f"[{target_el['index']}] {target_el['label']} @ ({cx}, {cy})"
        elif result.get("answer"):
            input_el = next((e for e in elements if e.get("is_input")), None)
            if input_el:
                cx, cy = input_el["center"]
                tap(ADB_TARGET, cx, cy)
                time.sleep(0.5)
                input_text(ADB_TARGET, result["answer"])
                time.sleep(0.4)
                hide_keyboard_if_open(ADB_TARGET)
                result["tapped"] = f"Typed essay @ ({cx}, {cy})"

    return {"result": result, "elements": elements}


@app.post("/solve")
def api_solve(provider: str = "gemini", auto_tap: bool = False):
    data = solve_current_screen(provider=provider, auto_tap=auto_tap)
    return data["result"]


def interactive_cli():
    print(f"=== Sionik AI Solver (Target HP: {ADB_TARGET}) ===")
    print("Server API juga berjalan di http://0.0.0.0:8000/solve")
    print("Tekan [Enter] untuk jawab dengan Gemini (fallback Groq).")
    print("Ketik 'g' + [Enter] untuk Groq, 'm' + [Enter] untuk Gemini + screenshot, atau 'q' keluar.\n")

    while True:
        cmd = input("> ").strip().lower()
        if cmd == "q":
            break
        provider = "groq" if cmd == "g" else "gemini"
        force_ss = cmd == "m"
        try:
            print(f"Membaca layar HP & memproses dengan {provider.upper()}...")
            data = solve_current_screen(provider=provider, auto_tap=False, force_screenshot=force_ss)
            res = data["result"]
            print("\n--- HASIL AI ---")
            print(f"Soal       : {res.get('question_summary')}")
            print(f"Jawaban    : {res.get('answer')}")
            print(f"Tap Target : {res.get('tap_target')} (index={res.get('tap_index')})")
            print(f"Penjelasan : {res.get('explanation')}")
            print("----------------\n")

            target_el = _find_best_tap_element(
                data["elements"], res.get("tap_index"), res.get("tap_target", "")
            )
            if target_el:
                ans = input(f"Klik '{target_el['label']}' di HP sekarang? [y/N]: ").strip().lower()
                if ans == "y":
                    cx, cy = target_el["center"]
                    tap(ADB_TARGET, cx, cy)
                    print(f"Berhasil tap '{target_el['label']}' di ({cx}, {cy})\n")
        except Exception as e:
            print(f"Error: {e}\n")


def watch_loop(interval: int = 6, auto_next: bool = False):
    print(f"=== Mode AUTO-WATCH aktif (Target HP: {ADB_TARGET}, interval {interval}s, auto_next={auto_next}) ===")
    print("Laptop akan otomatis membaca soal baru di layar HP dan tap jawabannya.")
    print("Hemat kuota: layar non-kuis, timer berjalan, dan soal yang sudah dijawab dilewati.")
    print("Tekan Ctrl+C untuk berhenti.\n")

    seen_hashes: deque[str] = deque(maxlen=100)
    last_skip_reason = ""

    while True:
        try:
            if not ensure_connected(ADB_TARGET):
                print("[Menunggu koneksi Tailscale/ADB ke HP...]")
                time.sleep(interval)
                continue

            elements = dump_ui_elements(ADB_TARGET)
            ok, info = _is_screen_worth_solving(elements)
            if not ok:
                if info != last_skip_reason:
                    print(f"[{time.strftime('%H:%M:%S')}] Skip: {info}")
                    last_skip_reason = info
                time.sleep(interval)
                continue
            last_skip_reason = ""

            fp = _screen_fingerprint(elements)
            if fp in seen_hashes:
                time.sleep(interval)
                continue

            print(f"[{time.strftime('%H:%M:%S')}] Soal/layar baru ({info}), memproses AI...")
            data = solve_current_screen(provider="gemini", auto_tap=True, elements=elements)
            seen_hashes.append(fp)
            res = data["result"]

            if not res.get("is_question", True):
                print("  [Bukan halaman soal, tidak melakukan tap.]")
                print("-" * 40)
            else:
                print(f"  Soal    : {res.get('question_summary')}")
                print(f"  Jawaban : {res.get('answer')}")
                if res.get("tapped"):
                    print(f"  Tapped  : {res['tapped']}")
                    if auto_next:
                        next_el = _find_best_tap_element(elements, None, "Lanjut")
                        if next_el:
                            time.sleep(1.5)
                            nx, ny = next_el["center"]
                            tap(ADB_TARGET, nx, ny)
                            print(f"  Next    : Tap 'Lanjut' @ ({nx}, {ny})")
                print("-" * 40)
        except Exception as e:
            print(f"[Watch Error: {e}]")
        time.sleep(interval)


_SOAL_NUM_RE = re.compile(r"^soal\s+(\d+)(?:\s+dari\s+(\d+))?$", re.IGNORECASE)
_OPTION_RE = re.compile(r"^([A-E])\.\s*(.+)$", re.IGNORECASE)


def _parse_question_from_elements(
    elements: list[dict], assume_in_body: bool = False, skip_title: str = ""
) -> dict:
    grid_indices = _grid_number_indices(elements)
    q_num = ""
    total_q = ""
    q_parts: list[str] = []
    options: list[dict] = []
    seen_header = assume_in_body
    has_image_node = False
    is_essay_header = False
    input_el = None
    exam_title = ""
    skip_norm = _norm(skip_title)

    for e in elements:
        if e.get("is_input"):
            if input_el is None:
                input_el = e
            continue
        if e.get("is_image"):
            has_image_node = True
            continue
        if e["index"] in grid_indices:
            continue
        lbl = " ".join(e["label"].split())
        if not lbl:
            continue
        low = lbl.lower()
        if skip_norm and low == skip_norm:
            continue
        if low in _UI_BOILERPLATE or (not e["clickable"] and _TIMER_NOISE_RE.search(low) and len(lbl) <= 25):
            continue

        m_num = _SOAL_NUM_RE.match(lbl)
        if m_num:
            q_num = m_num.group(1)
            if m_num.group(2):
                total_q = m_num.group(2)
            seen_header = True
            continue

        if low in {"pilihan ganda", "esai", "essay"}:
            seen_header = True
            if low in {"esai", "essay"}:
                is_essay_header = True
            continue

        m_opt = _OPTION_RE.match(lbl)
        if e["clickable"] and m_opt:
            options.append({"letter": m_opt.group(1).upper(), "label": lbl, "element": e})
            continue

        if not seen_header and not e["clickable"] and not exam_title:
            exam_title = lbl
            continue

        if seen_header and not e["clickable"] and lbl not in q_parts:
            q_parts.append(lbl)

    full_text = " ".join(q_parts).strip()
    q_type = "essay" if (is_essay_header or (input_el is not None and not options)) else "mcq"
    return {
        "num": q_num,
        "total": total_q,
        "title": exam_title,
        "type": q_type,
        "text": full_text,
        "options": options,
        "input_element": input_el,
        "needs_image": has_image_node or len(full_text) < 6,
    }


def _find_grid_button(elements: list[dict], num: str) -> dict | None:
    grid_indices = _grid_number_indices(elements)
    for e in elements:
        if e["index"] in grid_indices and e["clickable"] and e["label"].strip() == str(num):
            return e
    return None


def _dump_nonempty(retries: int = 2) -> list[dict]:
    for i in range(retries + 1):
        els = dump_ui_elements(ADB_TARGET)
        if els:
            return els
        if i < retries:
            time.sleep(0.8)
    return []


def _dump_with_retry(prev_num: str | None = None, attempts: int = 4) -> list[dict]:
    for _ in range(attempts):
        els = _dump_nonempty(retries=1)
        parsed = _parse_question_from_elements(els)
        if prev_num is None and els:
            return els
        if prev_num is not None and parsed["num"] and parsed["num"] != prev_num:
            return els
        time.sleep(1.5)
    return _dump_nonempty(retries=1)


def _scroll_to_bottom(elements: list[dict], max_scrolls: int = 3) -> list[dict]:
    """Scroll layar ke bawah sampai mentok (fingerprint tidak berubah)."""
    cur_elements = elements
    for _ in range(max_scrolls):
        prev_fp = _screen_fingerprint(cur_elements)
        scroll_down(ADB_TARGET)
        time.sleep(0.8)
        new_els = _dump_nonempty(retries=1)
        if not new_els or _screen_fingerprint(new_els) == prev_fp:
            break
        cur_elements = new_els
    return cur_elements


def _scrape_question_with_scroll(elements: list[dict], max_scrolls: int = 3) -> tuple[dict, list[dict]]:
    """Baca soal sambil scroll layar sampai mentok ke bawah agar tidak ada teks/opsi terpotong."""
    parsed = _parse_question_from_elements(elements)
    q_num = parsed["num"]
    total = parsed["total"]
    exam_title = parsed["title"]
    q_type = parsed["type"]
    text_parts = [parsed["text"]] if parsed["text"] else []
    options_map: dict[str, str] = {o["letter"]: o["label"] for o in parsed["options"]}
    needs_image = parsed["needs_image"]
    image_paths: list[str] = []

    if needs_image and q_num:
        try:
            image_paths.append(take_screenshot(ADB_TARGET, out_path=f"screen_q{q_num}_1.png"))
        except Exception as e:
            print(f"  [Info: Screenshot soal {q_num} gagal: {e}]")

    cur_elements = elements
    for s_idx in range(max_scrolls):
        prev_fp = _screen_fingerprint(cur_elements)
        scroll_down(ADB_TARGET)
        time.sleep(0.8)
        new_elements = _dump_nonempty(retries=1)
        if not new_elements or _screen_fingerprint(new_elements) == prev_fp:
            break

        cur_elements = new_elements
        new_parsed = _parse_question_from_elements(
            cur_elements, assume_in_body=True, skip_title=exam_title
        )
        if new_parsed["type"] == "essay":
            q_type = "essay"
        if new_parsed["text"] and new_parsed["text"] not in text_parts:
            text_parts.append(new_parsed["text"])
        for o in new_parsed["options"]:
            if o["letter"] not in options_map:
                options_map[o["letter"]] = o["label"]
        if new_parsed["needs_image"]:
            needs_image = True
        if needs_image and q_num:
            try:
                image_paths.append(take_screenshot(ADB_TARGET, out_path=f"screen_q{q_num}_{s_idx + 2}.png"))
            except Exception:
                pass

    ordered_opts = [options_map[k] for k in sorted(options_map.keys())]
    merged = {
        "num": q_num,
        "total": total,
        "type": q_type,
        "text": " ".join(text_parts).strip(),
        "options": ordered_opts,
        "needs_image": needs_image,
        "image_paths": image_paths,
    }
    return merged, cur_elements


def _find_next_button_with_scroll(elements: list[dict]) -> tuple[dict | None, list[dict]]:
    btn = _find_best_tap_element(elements, None, "Lanjut")
    if btn:
        return btn, elements
    for _ in range(2):
        scroll_down(ADB_TARGET)
        time.sleep(0.8)
        new_els = _dump_nonempty(retries=1)
        if new_els:
            elements = new_els
        btn = _find_best_tap_element(elements, None, "Lanjut")
        if btn:
            return btn, elements
    return None, elements


_REQUIRED_QUIZ_MARKERS = {
    "soal saat ini",
    "ditandai ragu",
    "soal sudah dijawab",
    "belum dijawab",
    "waktu pengerjaan",
}

_QUESTION_TYPE_MARKERS = {"pilihan ganda", "esai", "essay"}


def _is_active_quiz_screen(elements: list[dict]) -> tuple[bool, dict, str]:
    ok, info = _is_screen_worth_solving(elements)
    if not ok:
        return False, {}, info

    screen_labels = {" ".join(e["label"].split()).lower() for e in elements if e["label"]}
    missing = [m for m in sorted(_REQUIRED_QUIZ_MARKERS) if m not in screen_labels]
    if missing or not (screen_labels & _QUESTION_TYPE_MARKERS):
        return False, {}, f"Masih di dashboard/luar halaman soal ({info})"

    parsed = _parse_question_from_elements(elements)
    if not parsed["num"]:
        return False, parsed, f"Menunggu nomor soal muncul ({info})"

    has_quiz_controls = (
        len(parsed["options"]) >= 2
        or parsed.get("input_element") is not None
        or _find_best_tap_element(elements, None, "Lanjut") is not None
        or parsed["needs_image"]
    )
    if not has_quiz_controls:
        return False, parsed, f"Menunggu halaman soal siap ({info})"
    return True, parsed, info


def _wait_until_quiz_screen(poll_interval: int = 5) -> list[dict]:
    print("Menunggu Anda membuka aplikasi Sionik dan masuk ke halaman soal...")
    print("(0 token AI & tanpa tap selama masih di luar soal. Tekan Ctrl+C untuk batal.)\n")
    last_status = ""
    while True:
        try:
            if not ensure_connected(ADB_TARGET):
                status = "Menunggu koneksi Tailscale/ADB ke HP..."
                if status != last_status:
                    print(f"[{time.strftime('%H:%M:%S')}] {status}")
                    last_status = status
                time.sleep(poll_interval)
                continue

            elements = _dump_nonempty(retries=1)
            if not elements:
                time.sleep(poll_interval)
                continue
            ready, parsed, info = _is_active_quiz_screen(elements)
            if ready:
                print(f"[{time.strftime('%H:%M:%S')}] Halaman soal terdeteksi (Soal {parsed['num']}), memulai proses...")
                time.sleep(0.8)
                fresh = _dump_nonempty(retries=2)
                return fresh or elements

            if info != last_status:
                print(f"[{time.strftime('%H:%M:%S')}] Menunggu: {info}")
                last_status = info
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Menunggu ({e})")
        time.sleep(poll_interval)


def _is_visible_on_screen(el_dict: dict | None) -> bool:
    if not el_dict:
        return False
    node = el_dict.get("element", el_dict) if isinstance(el_dict, dict) else el_dict
    cy = node.get("center", (0, 0))[1]
    return 250 <= cy <= 2090


def _scroll_until_found(elements: list[dict], finder, max_scrolls: int = 3) -> tuple[object, list[dict], dict]:
    """Scroll dulu sampai mentok ke bawah sebelum menjawab; jika target tergulir ke atas, scroll naik mencarinya."""
    elements = _scroll_to_bottom(elements, max_scrolls=max_scrolls)
    parsed = _parse_question_from_elements(elements, assume_in_body=True)
    found = finder(parsed)
    if _is_visible_on_screen(found):
        return found, elements, parsed

    for _ in range(max_scrolls):
        prev_fp = _screen_fingerprint(elements)
        scroll_up(ADB_TARGET)
        time.sleep(0.8)
        new_els = _dump_nonempty(retries=1)
        if not new_els or _screen_fingerprint(new_els) == prev_fp:
            break
        elements = new_els
        parsed = _parse_question_from_elements(elements, assume_in_body=True)
        found = finder(parsed)
        if _is_visible_on_screen(found):
            return found, elements, parsed
    return found, elements, parsed


def _build_solved_quiz(scraped: list[dict], answers: dict[str, str]) -> list[dict]:
    def _sort_key(q: dict) -> int:
        return int(q["num"]) if str(q.get("num", "")).isdigit() else 9999

    solved = []
    for q in sorted(scraped, key=_sort_key):
        num = q["num"]
        ans = answers.get(num, "")
        ans_text = ans
        if q.get("type") == "mcq" and ans:
            match_opt = next((o for o in q.get("options", []) if o.upper().startswith(f"{ans}.")), "")
            if match_opt:
                ans_text = match_opt
        solved.append({
            "num": num,
            "type": q.get("type", "mcq"),
            "text": q["text"],
            "options": q.get("options", []),
            "answer": ans,
            "answer_text": ans_text,
        })
    return solved


def _jump_to_question(elements: list[dict], target_num: str, steps_back_hint: int) -> list[dict]:
    for _ in range(3):
        btn = _find_grid_button(elements, target_num)
        if btn and 0 < btn["center"][0] < 1080 and 0 < btn["center"][1] < 2400:
            tap(ADB_TARGET, *btn["center"])
            time.sleep(1.5)
            return _dump_with_retry()
        scroll_up(ADB_TARGET)
        time.sleep(0.8)
        up_els = _dump_nonempty(retries=1)
        if not up_els:
            break
        elements = up_els

    for _ in range(max(0, steps_back_hint)):
        back_btn = _find_best_tap_element(elements, None, "Kembali")
        if not back_btn:
            break
        cur = _parse_question_from_elements(elements)["num"]
        tap(ADB_TARGET, *back_btn["center"])
        time.sleep(1.0)
        elements = _dump_with_retry(prev_num=cur)
        if _parse_question_from_elements(elements)["num"] == str(target_num):
            break
    return elements


def run_batch_mode(start_from_one: bool = False, chunk_size: int = 15):
    print(f"=== Mode BATCH SCRAPE & SOLVE aktif (Target HP: {ADB_TARGET}) ===")
    elements = _wait_until_quiz_screen()
    if start_from_one and _parse_question_from_elements(elements)["num"] != "1":
        elements = _jump_to_question(elements, "1", steps_back_hint=60)

    # Tahap 1: Scraping seluruh soal + auto-scroll (0 token AI)
    scraped: list[dict] = []
    scraped_nums: set[str] = set()
    print("\n[Tahap 1/3] Mengambil seluruh soal dari HP + auto-scroll (0 token AI)...")
    while True:
        merged, elements = _scrape_question_with_scroll(elements)
        q_num = merged["num"]
        if not q_num or q_num in scraped_nums:
            break

        scraped_nums.add(q_num)
        scraped.append(merged)
        img_tag = " [GAMBAR]" if merged["needs_image"] else ""
        type_tag = "ESAI" if merged["type"] == "essay" else f"{len(merged['options'])} opsi"
        print(f"  + Soal {q_num}/{merged['total'] or '?'} tersimpan ({type_tag}){img_tag}")

        next_btn, elements = _find_next_button_with_scroll(elements)
        if not next_btn or (merged["total"] and q_num == merged["total"]):
            break
        tap(ADB_TARGET, *next_btn["center"])
        time.sleep(1.5)
        elements = _dump_with_retry(prev_num=q_num)

    if not scraped:
        print("Tidak ada soal yang berhasil di-scrape.")
        return

    Path("scraped_quiz.json").write_text(json.dumps(scraped, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tahap 2: Kirim JSON soal ke Gemini 1-shot (fallback batch Gemini / Groq) -> simpan solved_quiz.json
    text_all = [q for q in scraped if not q["needs_image"] and (q["options"] or q["type"] == "essay")]
    image_questions = [q for q in scraped if q["needs_image"] or (q["type"] == "mcq" and not q["options"])]
    answers: dict[str, str] = {}

    if text_all:
        print(f"\n[Tahap 2/3] Mengirim file JSON ({len(text_all)} soal) langsung ke Gemini...")
        try:
            answers.update(solve_full_json_gemini(text_all))
            print(f"  1-Shot JSON Gemini selesai: {len(answers)} jawaban diterima")
        except Exception as e:
            print(f"  [1-Shot Gemini gagal/limit ({e}), lanjut batch terpecah (Gemini -> fallback Groq)...]")

        missing_text = [q for q in text_all if q["num"] not in answers]
        if missing_text:
            mcq_rem = [q for q in missing_text if q["type"] == "mcq"]
            essay_rem = [q for q in missing_text if q["type"] == "essay"]
            for i in range(0, len(mcq_rem), chunk_size):
                chunk = mcq_rem[i : i + chunk_size]
                try:
                    batch_res = solve_batch_gemini(chunk)
                except Exception as ge:
                    print(f"  [Batch PG Gemini limit ({ge}), pindah ke Groq...]")
                    batch_res = solve_batch_groq(chunk)
                answers.update(batch_res)
                print(f"  Batch PG {i // chunk_size + 1}: {len(batch_res)} jawaban diterima")
            for i in range(0, len(essay_rem), 10):
                chunk = essay_rem[i : i + 10]
                try:
                    batch_res = solve_essay_batch_gemini(chunk)
                except Exception as ge:
                    print(f"  [Batch Esai Gemini limit ({ge}), pindah ke Groq...]")
                    batch_res = solve_essay_batch_groq(chunk)
                answers.update(batch_res)
                print(f"  Batch Esai {i // 10 + 1}: {len(batch_res)} jawaban diterima")

    if image_questions:
        print(f"  Memproses {len(image_questions)} soal gambar lewat Gemini Vision...")
    for q in image_questions:
        ui_txt = f"Soal {q['num']}: {q['text']}\n" + "\n".join(q["options"])
        try:
            res = solve_with_gemini(ui_txt, q.get("image_paths") or None)
            if q["type"] == "essay" or not q["options"]:
                if res.get("answer"):
                    answers[q["num"]] = str(res["answer"]).strip()
            else:
                m_opt = _OPTION_RE.match(res.get("tap_target") or res.get("answer", ""))
                if m_opt:
                    answers[q["num"]] = m_opt.group(1).upper()
        except Exception as e:
            print(f"  [Gagal jawab soal gambar {q['num']}: {e}]")

    solved_quiz = _build_solved_quiz(scraped, answers)
    Path("solved_quiz.json").write_text(json.dumps(solved_quiz, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("batch_answers.json").write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  File kunci jawaban dibuat: solved_quiz.json ({len(solved_quiz)} soal)")

    # Tahap 3: Kembali ke soal awal berdasarkan solved_quiz.json lalu klik/ketik semua jawaban
    first_num = solved_quiz[0]["num"]
    print(f"\n[Tahap 3/3] Kembali ke Soal {first_num} dan mengisi {len(answers)} jawaban dari solved_quiz.json...")
    elements = _dump_nonempty(retries=2)
    elements = _jump_to_question(elements, first_num, steps_back_hint=len(solved_quiz))
    solved_by_num = {q["num"]: q for q in solved_quiz}

    for idx, q in enumerate(solved_quiz):
        parsed = _parse_question_from_elements(elements)
        q_num = parsed["num"]
        q_record = solved_by_num.get(q_num, q)
        ans_val = q_record.get("answer", "")
        if ans_val:
            if q_record["type"] == "essay" or parsed["type"] == "essay":
                input_el, elements, parsed = _scroll_until_found(
                    elements, lambda p: p.get("input_element")
                )
                if input_el:
                    cx, cy = input_el["center"]
                    tap(ADB_TARGET, cx, cy)
                    time.sleep(0.5)
                    input_text(ADB_TARGET, ans_val)
                    time.sleep(0.4)
                    if hide_keyboard_if_open(ADB_TARGET):
                        time.sleep(0.5)
                        elements = _dump_nonempty(retries=1) or elements
                    print(f"  Soal {q_num} [ESAI]: Ketik jawaban ({len(ans_val)} karakter) @ ({cx}, {cy})")
                else:
                    print(f"  Soal {q_num} [ESAI]: Kolom input tidak ditemukan di layar")
            else:
                matched_opt, elements, parsed = _scroll_until_found(
                    elements, lambda p, target=ans_val: next((o for o in p["options"] if o["letter"] == target), None)
                )
                if matched_opt:
                    cx, cy = matched_opt["element"]["center"]
                    tap(ADB_TARGET, cx, cy)
                    print(f"  Soal {q_num}: Tap {ans_val} @ ({cx}, {cy})")
                else:
                    print(f"  Soal {q_num}: Opsi {ans_val} tidak ditemukan di layar")
        else:
            print(f"  Soal {q_num}: Tidak ada jawaban di batch")

        if idx < len(solved_quiz) - 1:
            next_btn, elements = _find_next_button_with_scroll(elements)
            if not next_btn:
                break
            time.sleep(0.8)
            tap(ADB_TARGET, *next_btn["center"])
            time.sleep(1.5)
            elements = _dump_with_retry(prev_num=q_num)

    print("\nSelesai! Silakan periksa kembali jawaban di HP sebelum klik Selesai/Kumpulkan.")
    print("\n" + format_quota_report())


if __name__ == "__main__":
    t = threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"),
        daemon=True,
    )
    if "--quota" in sys.argv:
        print(format_quota_report())
    elif "--server-only" in sys.argv:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    elif "--batch" in sys.argv:
        run_batch_mode(start_from_one="--from-1" in sys.argv)
    elif "--watch" in sys.argv:
        t.start()
        watch_loop(auto_next="--auto-next" in sys.argv)
    else:
        t.start()
        interactive_cli()
