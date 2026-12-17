import json
import os
import threading
import time
from pathlib import Path
from google import genai
from groq import Groq
from PIL import Image

_lock = threading.Lock()
_gemini_idx = 0
_groq_idx = 0
_STATS_FILE = Path("usage_stats.json")

SYSTEM_PROMPT = """Kamu adalah asisten akademik cerdas untuk menjawab soal ujian dari layar aplikasi Android.
Analisa daftar elemen UI (format: [index] teks) dan/atau screenshot yang diberikan.
Aturan:
1. Jika layar BUKAN halaman soal/kuis/tugas (misalnya beranda, menu, daftar mata kuliah, login, atau aplikasi lain), set "is_question": false, "needs_image": false, "tap_index": null, dan kosongkan "tap_target".
2. Jika ini halaman soal, tetapi teks soal hilang/terpotong atau mengacu pada gambar yang tidak terlihat di teks UI (dan kamu tidak diberi screenshot), set "is_question": true dan "needs_image": true.
3. Jika soal pilihan ganda terbaca, kamu WAJIB memilih jawaban paling benar dan mengisi "answer", "tap_index" (angka index elemen pilihan jawaban), serta "tap_target" (teks pilihan jawaban). Jangan mengosongkan jawaban.
Kembalikan HANYA JSON valid:
{
  "is_question": true,
  "needs_image": false,
  "question_summary": "ringkasan singkat soal",
  "answer": "jawaban yang dipilih",
  "tap_index": 71,
  "tap_target": "teks persis elemen yang harus diklik (atau kosong jika esai/bukan soal)",
  "explanation": "penjelasan singkat 1 kalimat"
}"""

BATCH_SYSTEM_PROMPT = """Kamu adalah asisten akademik untuk menjawab kumpulan soal pilihan ganda sekaligus.
Untuk setiap soal, pilih SATU huruf jawaban yang paling benar (A, B, C, D, atau E).
Kembalikan HANYA JSON valid dengan format persis seperti ini (tanpa penjelasan panjang):
{"answers": {"1": "A", "2": "B"}}"""

ESSAY_BATCH_SYSTEM_PROMPT = """Kamu adalah asisten akademik untuk menjawab kumpulan soal esai secara ringkas dan tepat.
Aturan jawaban esai:
- Jawab singkat, padat, akurat (1 sampai 3 kalimat).
- Wajib satu baris tanpa baris baru (newline) dan hanya memakai huruf/angka/tanda baca ASCII standar (tanpa markdown atau simbol aneh).
Kembalikan HANYA JSON valid:
{"answers": {"1": "jawaban singkat soal 1", "2": "jawaban singkat soal 2"}}"""

FULL_JSON_SYSTEM_PROMPT = """Kamu adalah asisten akademik. Kamu diberi array JSON berisi daftar soal ujian (type "mcq" = pilihan ganda, type "essay" = esai).
Aturan:
- Untuk type "mcq", jawab HANYA dengan SATU huruf kapital pilihan yang paling benar ("A", "B", "C", "D", atau "E").
- Untuk type "essay", jawab ringkas (1-3 kalimat), satu baris tanpa newline, hanya ASCII standar tanpa markdown.
Kembalikan HANYA JSON valid berbentuk map nomor soal ke jawaban:
{"answers": {"1": "E", "2": "A", "3": "jawaban esai singkat"}}"""


def _record_usage(provider: str, key: str, model: str, tokens: int = 0, headers: dict | None = None) -> None:
    masked = f"{key[:8]}...{key[-4:]}" if len(key) > 12 else key
    with _lock:
        stats = {}
        if _STATS_FILE.exists():
            try:
                stats = json.loads(_STATS_FILE.read_text(encoding="utf-8"))
            except Exception:
                stats = {}
        bucket = stats.setdefault(provider, {}).setdefault(masked, {"requests": 0, "tokens": 0})
        bucket["requests"] += 1
        bucket["tokens"] += int(tokens or 0)
        bucket["last_model"] = model
        bucket["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if headers:
            rem_req = headers.get("x-ratelimit-remaining-requests")
            lim_req = headers.get("x-ratelimit-limit-requests")
            rem_tok = headers.get("x-ratelimit-remaining-tokens")
            rst_req = headers.get("x-ratelimit-reset-requests")
            if rem_req is not None:
                bucket["remaining_requests"] = f"{rem_req}/{lim_req}"
            if rem_tok is not None:
                bucket["remaining_tokens_rpm"] = rem_tok
            if rst_req is not None:
                bucket["reset_in"] = rst_req
        _STATS_FILE.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def format_quota_report() -> str:
    if not _STATS_FILE.exists():
        return "Belum ada catatan pemakaian API di usage_stats.json."
    stats = json.loads(_STATS_FILE.read_text(encoding="utf-8"))
    lines = ["=== Laporan Pemakaian & Sisa Kuota API ==="]
    for provider, keys in stats.items():
        lines.append(f"\n[{provider.upper()}]")
        for k, info in keys.items():
            rem = info.get("remaining_requests", "-")
            rst = info.get("reset_in", "-")
            lines.append(
                f"  Key {k}: {info['requests']} req | {info['tokens']} tok | "
                f"Sisa req: {rem} (reset: {rst}) | Model: {info.get('last_model', '-')}"
            )
    return "\n".join(lines)


def _parse_json_response(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Respons AI kosong")
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Respons JSON bukan object")
    if data.get("is_question") and not data.get("needs_image") and not str(data.get("answer", "")).strip():
        raise ValueError("AI mengembalikan jawaban kosong untuk soal aktif")
    return data


def _parse_batch_json(raw: str, single_letter: bool = True) -> dict[str, str]:
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Respons batch AI kosong")
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    answers = data.get("answers", data) if isinstance(data, dict) else {}
    if not isinstance(answers, dict) or not answers:
        raise ValueError("JSON batch tidak berisi map jawaban")
    out: dict[str, str] = {}
    for k, v in answers.items():
        val = " ".join(str(v).split())
        if not val:
            continue
        out[str(k).strip()] = val.upper()[:1] if single_letter else val
    return out


def _prepare_image(image_path: str) -> Image.Image:
    img = Image.open(image_path)
    img.thumbnail((1080, 1920))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _next_ordered_keys(env_name: str, is_gemini: bool) -> list[str]:
    global _gemini_idx, _groq_idx
    keys = [k.strip() for k in os.getenv(env_name, "").split(",") if k.strip()]
    if not keys:
        raise RuntimeError(f"{env_name} kosong di .env")
    with _lock:
        if is_gemini:
            start = _gemini_idx % len(keys)
            _gemini_idx += 1
        else:
            start = _groq_idx % len(keys)
            _groq_idx += 1
    return keys[start:] + keys[:start]


def _groq_call(client: Groq, key: str, model_name: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    kwargs: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if "gpt-oss" in model_name:
        kwargs["reasoning_effort"] = "low"

    raw_resp = client.chat.completions.with_raw_response.create(**kwargs)
    parsed = raw_resp.parse()
    tokens = getattr(getattr(parsed, "usage", None), "total_tokens", 0)
    _record_usage("groq", key, model_name, tokens=tokens, headers=dict(raw_resp.headers))
    return parsed.choices[0].message.content


def solve_with_gemini(ui_text: str, image_path: str | list[str] | None = None) -> dict:
    ordered_keys = _next_ordered_keys("GEMINI_API_KEYS", is_gemini=True)
    contents: list = [f"{SYSTEM_PROMPT}\n\nElemen UI layar:\n{ui_text}"]
    paths = [image_path] if isinstance(image_path, str) else (image_path or [])
    for p in paths:
        if p and Path(p).exists():
            contents.append(_prepare_image(p))

    last_err = None
    for idx, key in enumerate(ordered_keys, 1):
        try:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
            )
            tokens = getattr(getattr(resp, "usage_metadata", None), "total_token_count", 0)
            _record_usage("gemini", key, "gemini-3.5-flash-lite", tokens=tokens)
            return _parse_json_response(resp.text)
        except Exception as e:
            last_err = e
            print(f"[Gemini key #{idx} gagal/limit, pindah ke key berikutnya: {e}]")
    raise RuntimeError(f"Semua Gemini API key gagal: {last_err}")


def solve_with_groq(ui_text: str) -> dict:
    ordered_keys = _next_ordered_keys("GROQ_API_KEYS", is_gemini=False)
    models_to_try = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]

    last_err = None
    for idx, key in enumerate(ordered_keys, 1):
        client = Groq(api_key=key, timeout=25.0)
        for model_name in models_to_try:
            try:
                content = _groq_call(
                    client,
                    key,
                    model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Elemen UI layar:\n{ui_text}"},
                    ],
                    temperature=0.2,
                    max_tokens=2048,
                )
                return _parse_json_response(content)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if "model_not_found" in msg or isinstance(e, (ValueError, json.JSONDecodeError)):
                    print(f"[Groq key #{idx} ({model_name}) respons tidak valid, coba model berikutnya: {e}]")
                    continue
                print(f"[Groq key #{idx} ({model_name}) gagal/limit, pindah ke key berikutnya: {e}]")
                break
    raise RuntimeError(f"Semua Groq API key gagal: {last_err}")


def _format_batch_prompt(questions: list[dict], include_options: bool = True) -> str:
    blocks = []
    for q in questions:
        if include_options and q.get("options"):
            opts = " | ".join(q["options"])
            blocks.append(f"Soal {q['num']}: {q['text']}\nOpsi: {opts}")
        else:
            blocks.append(f"Soal {q['num']}: {q['text']}")
    return "\n\n".join(blocks)


def _run_batch_groq(system_prompt: str, prompt_text: str, single_letter: bool) -> dict[str, str]:
    ordered_keys = _next_ordered_keys("GROQ_API_KEYS", is_gemini=False)
    models_to_try = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]

    last_err = None
    for idx, key in enumerate(ordered_keys, 1):
        client = Groq(api_key=key, timeout=40.0)
        for model_name in models_to_try:
            try:
                content = _groq_call(
                    client,
                    key,
                    model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_text},
                    ],
                    temperature=0.1,
                    max_tokens=2048,
                )
                return _parse_batch_json(content, single_letter=single_letter)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if "model_not_found" in msg or isinstance(e, (ValueError, json.JSONDecodeError)):
                    print(f"[Batch Groq key #{idx} ({model_name}) coba model berikutnya: {e}]")
                    continue
                print(f"[Batch Groq key #{idx} ({model_name}) gagal/limit: {e}]")
                break
    raise RuntimeError(f"Semua Groq API key batch gagal: {last_err}")


def _run_batch_gemini(system_prompt: str, prompt_text: str, single_letter: bool) -> dict[str, str]:
    ordered_keys = _next_ordered_keys("GEMINI_API_KEYS", is_gemini=True)
    full_prompt = f"{system_prompt}\n\n{prompt_text}"

    last_err = None
    for idx, key in enumerate(ordered_keys, 1):
        try:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[full_prompt],
            )
            tokens = getattr(getattr(resp, "usage_metadata", None), "total_token_count", 0)
            _record_usage("gemini", key, "gemini-3.5-flash-lite", tokens=tokens)
            return _parse_batch_json(resp.text, single_letter=single_letter)
        except Exception as e:
            last_err = e
            print(f"[Batch Gemini key #{idx} gagal/limit: {e}]")
    raise RuntimeError(f"Semua Gemini API key batch gagal: {last_err}")


def solve_batch_groq(questions: list[dict]) -> dict[str, str]:
    return _run_batch_groq(BATCH_SYSTEM_PROMPT, _format_batch_prompt(questions, True), single_letter=True)


def solve_batch_gemini(questions: list[dict]) -> dict[str, str]:
    return _run_batch_gemini(BATCH_SYSTEM_PROMPT, _format_batch_prompt(questions, True), single_letter=True)


def solve_essay_batch_groq(questions: list[dict]) -> dict[str, str]:
    return _run_batch_groq(ESSAY_BATCH_SYSTEM_PROMPT, _format_batch_prompt(questions, False), single_letter=False)


def solve_essay_batch_gemini(questions: list[dict]) -> dict[str, str]:
    return _run_batch_gemini(ESSAY_BATCH_SYSTEM_PROMPT, _format_batch_prompt(questions, False), single_letter=False)


def solve_full_json_gemini(questions: list[dict]) -> dict[str, str]:
    """Kirim seluruh array JSON soal langsung dalam 1 request ke Gemini (rotasi 3 key)."""
    compact = [
        {
            "num": q["num"],
            "type": q.get("type", "mcq"),
            "text": q["text"],
            **({"options": q["options"]} if q.get("options") else {}),
        }
        for q in questions
    ]
    payload = json.dumps(compact, ensure_ascii=False)
    ordered_keys = _next_ordered_keys("GEMINI_API_KEYS", is_gemini=True)
    full_prompt = f"{FULL_JSON_SYSTEM_PROMPT}\n\nData soal JSON:\n{payload}"

    last_err = None
    for idx, key in enumerate(ordered_keys, 1):
        try:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[full_prompt],
            )
            tokens = getattr(getattr(resp, "usage_metadata", None), "total_token_count", 0)
            _record_usage("gemini", key, "gemini-3.5-flash-lite", tokens=tokens)
            raw_map = _parse_batch_json(resp.text, single_letter=False)
            type_by_num = {str(q["num"]): q.get("type", "mcq") for q in questions}
            cleaned: dict[str, str] = {}
            for num, val in raw_map.items():
                if type_by_num.get(num, "mcq") == "mcq":
                    cleaned[num] = val.strip().upper()[:1]
                else:
                    cleaned[num] = val
            return cleaned
        except Exception as e:
            last_err = e
            print(f"[Full JSON Gemini key #{idx} gagal/limit: {e}]")
    raise RuntimeError(f"Semua Gemini API key gagal untuk full JSON: {last_err}")
