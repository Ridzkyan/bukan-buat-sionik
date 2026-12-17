# Sionik Wireless ADB AI Solver

Otomasi pembacaan dan pengerjaan soal aplikasi Android (`com.umkt.mobile_ujian_online`) secara nirkabel via **Tailscale + Wireless ADB** menggunakan prioritas **Gemini API** (rotasi multi-key) dengan fallback otomatis ke **Groq API**.

## Fitur Utama
- **100% Wireless via Tailscale + ADB (`port 5555`)** tanpa berpindah tab di HP.
- **Mode Batch Hemat Kuota (`--batch --from-1`):** Scrape seluruh soal dari awal hingga akhir (0 token AI), kirim dalam batch 15 soal/request, lalu tap seluruh jawaban otomatis.
- **Auto-Scroll & Soal Gambar:** Otomatis scroll layar jika opsi terpotong dan mendeteksi elemen gambar untuk diproses lewat Gemini Vision.
- **Mode Auto-Watch (`--watch` / `--watch --auto-next`):** Memantau layar Sionik secara berkala dan mengabaikan timer, jam sistem, serta aplikasi non-target.
- **Load Balancing & Quota Tracking:** Rotasi multi-key Gemini & Groq dengan pencatatan pemakaian di `usage_stats.json` (`--quota`).

## Setup Cepat
1. Salin `.env.example` menjadi `.env` lalu isi `ADB_TARGET` serta API key Gemini dan Groq Anda.
2. Install dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
3. Pastikan Tailscale aktif di laptop & HP, serta `adb tcpip 5555` sudah diaktifkan di HP.

## Perintah
```powershell
# Mode batch dari soal 1 sampai soal terakhir (paling hemat token)
python main.py --batch --from-1

# Mode pantau otomatis per soal
python main.py --watch
python main.py --watch --auto-next

# Mode interaktif manual di terminal laptop
python main.py

# Cek catatan pemakaian & sisa kuota API
python main.py --quota
```
