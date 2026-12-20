from __future__ import annotations

import atexit
import base64
import difflib
import json
import logging
import queue
import re
import subprocess
import sys
import threading
import unicodedata
import weakref
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

OcrMode = Literal["auto", "white", "nameplate", "raw"]

_TR_FOLD_TABLE = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ö": "o",
        "ö": "o",
        "Ü": "u",
        "ü": "u",
        "Ş": "s",
        "ş": "s",
        "Ç": "c",
        "ç": "c",
        "Ğ": "g",
        "ğ": "g",
    }
)

# Recognize OCR typos such as Lv.15, Lv,15, Lv15, 1v.15, L.15 (avoid matching words like "Lanetli")
_LEVEL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:lv|lvl|1v)\s*[.,:]?\s*|l\s*[.,:]\s*)(\d{1,3})\b\s*",
    re.IGNORECASE,
)
# Explicit trailing HP percentage like "%50.5", "% 50", "88.9%", or bare decimal "88.9" / "100.0"
_TRAILING_EXPLICIT_PCT_RE = re.compile(r"\s*%\s*\d+(?:[.,]\d*)?\s*%?(?:\s+[xX])?\s*$")
_TRAILING_NUM_PCT_RE = re.compile(r"\s+(\d{1,3}(?:[.,]\d*)?)\s*%(?:\s+[xX])?\s*$")
_TRAILING_BARE_DEC_PCT_RE = re.compile(r"\s+(\d{1,3}[.,]\d)\s*$")
# OCR misread of '%' as '96' followed by 1-3 digits and optional decimal (only stripped if value <= 100)
_TRAILING_96_PCT_RE = re.compile(r"\s+96(\d{1,3}(?:[.,]\d+)?)\s*%?\s*$")
_COORDS_FULL_RE = re.compile(r"^\s*[\(\[]?(\d{1,4})\s*[,;\s]\s*(\d{1,4})[\)\]]?\s*$")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9]+")
_HAS_LETTER_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]")
_GENERIC_METIN_REJECT_WORDS = frozenset(
    {
        "avci",
        "avcisi",
        "sandigi",
        "sandik",
        "kutu",
        "kutusu",
        "kitabi",
        "kitap",
        "tilsimi",
        "tilsim",
        "parcasi",
        "parca",
        "tozu",
        "toz",
    }
)
_METIN_WORD_RE = re.compile(r"\bmetin(?:i|in|e|de|den|ler|leri)?\b")
_IGNORE_MOD_TOKENS = frozenset({"metin", "metini", "tasi", "tas", "of", "lv", "lvl", "1v"})

logger = logging.getLogger(__name__)

_WINOCR_PS_SCRIPT = r"""
$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.IsGenericMethodDefinition -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($op, [Type]$resultType) {
    $task = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($op))
    $task.Wait()
    return $task.Result
}

$engine = $null
try {
    $lang = New-Object Windows.Globalization.Language("tr")
    if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
    }
} catch {}
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}

while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $resp = $null
    try {
        $req = $line | ConvertFrom-Json
        if ($req.cmd -eq "exit") {
            [Console]::Out.WriteLine('{"ok":true,"text":""}')
            [Console]::Out.Flush()
            break
        }
        if ($null -eq $engine) {
            throw "No Windows.Media.Ocr engine available"
        }
        if ($req.cmd -eq "status") {
            [Console]::Out.WriteLine((@{ok=$true; language=$engine.RecognizerLanguage.LanguageTag} | ConvertTo-Json -Compress))
            [Console]::Out.Flush()
            continue
        }
        $bytes = [System.Convert]::FromBase64String([string]$req.png_b64)
        $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        try {
            $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
            try {
                $writer.WriteBytes($bytes)
                [void](Await-WinRT ($writer.StoreAsync()) ([uint32]))
                [void](Await-WinRT ($writer.FlushAsync()) ([bool]))
                [void]$writer.DetachStream()
            } finally {
                $writer.Dispose()
            }
            $stream.Seek([uint64]0)
            $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $ocrResult = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $text = if ($null -ne $ocrResult) { [string]$ocrResult.Text } else { "" }
                $resp = @{ ok = $true; text = $text } | ConvertTo-Json -Compress
            } finally {
                if ($null -ne $bitmap) { $bitmap.Dispose() }
            }
        } finally {
            if ($null -ne $stream) { $stream.Dispose() }
        }
    } catch {
        $msg = $_.Exception.Message
        $resp = @{ ok = $false; text = ""; error = $msg } | ConvertTo-Json -Compress
    }
    [Console]::Out.WriteLine($resp)
    [Console]::Out.Flush()
}
"""


def normalize_tr(text: str) -> str:
    """Fold Turkish characters to ASCII lowercase and collapse whitespace."""
    if not text:
        return ""
    folded = text.translate(_TR_FOLD_TABLE).lower()
    decomposed = unicodedata.normalize("NFKD", folded)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())


def _has_metin_token(tokens: list[str]) -> bool:
    for tok in tokens:
        if tok in ("metin", "metini") or tok.startswith("metin"):
            return True
        if len(tok) >= 4 and difflib.SequenceMatcher(None, tok, "metin").ratio() >= 0.65:
            return True
        if len(tok) >= 4 and difflib.SequenceMatcher(None, tok, "metini").ratio() >= 0.65:
            return True
    return False


def _modifier_tokens(tokens: list[str]) -> list[str]:
    mods: list[str] = []
    for tok in tokens:
        if tok in _IGNORE_MOD_TOKENS or tok.isdigit():
            continue
        if re.match(r"^(?:lv|lvl|1v)\d*$", tok):
            continue
        if len(tok) >= 4 and (
            difflib.SequenceMatcher(None, tok, "metin").ratio() >= 0.65
            or difflib.SequenceMatcher(None, tok, "metini").ratio() >= 0.65
        ):
            continue
        if tok in ("md", "iri", "diri"):
            # Skip heavily fragmented OCR pieces of "Metini" when paired with another modifier
            continue
        mods.append(tok)
    return mods


def fuzzy_matches_metin(text: str, pattern: str) -> float:
    """Return a 0.0..1.0 fuzzy match score between OCR text and target pattern."""
    norm_text = normalize_tr(text)
    norm_pat = normalize_tr(pattern)
    if not norm_text or not norm_pat:
        return 0.0

    clean_text = " ".join(_NON_ALNUM_SPACE_RE.sub(" ", norm_text).split())
    clean_pat = " ".join(_NON_ALNUM_SPACE_RE.sub(" ", norm_pat).split())
    if not clean_text or not clean_pat:
        return 0.0

    raw_tokens = norm_text.split()
    text_tokens = clean_text.split()
    pat_tokens = clean_pat.split()

    is_generic_metin = clean_pat == "metin"
    if is_generic_metin:
        if any(tok in _GENERIC_METIN_REJECT_WORDS for tok in text_tokens):
            return 0.0
        # Reject single-word Turkish lookalikes like "Çetin"/"Getin"/"Yetin"
        if len(text_tokens) == 1 and len(text_tokens[0]) == 5 and text_tokens[0][1:] == "etin" and text_tokens[0][0] != "m":
            return 0.0
        if _METIN_WORD_RE.search(clean_text):
            return 1.0
    else:
        exact_pat_re = re.compile(rf"\b{re.escape(norm_pat)}\b")
        if exact_pat_re.search(norm_text):
            return 1.0
        exact_clean_re = re.compile(rf"\b{re.escape(clean_pat)}\b")
        if exact_clean_re.search(clean_text):
            return 1.0

    best = difflib.SequenceMatcher(None, clean_text, clean_pat).ratio()

    # Token-level sliding window handles prefixes like "Lv.15 Savaş Md:iri"
    if text_tokens and pat_tokens:
        p_len = len(pat_tokens)
        win_sizes = {p_len}
        if len(raw_tokens) >= p_len + 1:
            win_sizes.add(p_len + 1)
        for token_list, target_pat in ((raw_tokens, norm_pat), (text_tokens, clean_pat)):
            for win in sorted(win_sizes):
                if win <= 0 or win > len(token_list):
                    continue
                for idx in range(len(token_list) - win + 1):
                    candidate = " ".join(token_list[idx : idx + win])
                    if win == 1 and p_len == 1 and len(candidate) < max(4, len(target_pat) - 1):
                        continue
                    score = difflib.SequenceMatcher(None, candidate, target_pat).ratio()
                    if score > best:
                        best = score

    # Character-level sliding window for single-word patterns (e.g. "Metin" vs "Melini")
    if " " not in clean_pat:
        pat_len = len(clean_pat)
        min_tok_len = max(4, pat_len - 1) if pat_len >= 4 else max(2, pat_len - 1)
        for tok in text_tokens:
            if len(tok) < min_tok_len:
                continue
            if is_generic_metin and len(tok) == 5 and tok[1:] == "etin" and tok[0] != "m":
                continue
            if is_generic_metin and len(tok) > pat_len + 2 and "metin" in tok:
                # Reject concatenated names like "MetinBaba"
                continue
            score = difflib.SequenceMatcher(None, tok, clean_pat).ratio()
            if score > best:
                best = score
            if len(tok) > pat_len and not (is_generic_metin and len(tok) > pat_len + 2):
                w_lengths = (pat_len, pat_len + 1) if pat_len >= 5 else (pat_len - 1, pat_len, pat_len + 1)
                for w_len in w_lengths:
                    if w_len <= 0 or w_len > len(tok):
                        continue
                    for idx in range(len(tok) - w_len + 1):
                        sub = tok[idx : idx + w_len]
                        if is_generic_metin and len(sub) == 5 and sub[1:] == "etin" and sub[0] != "m":
                            continue
                        score = difflib.SequenceMatcher(None, sub, clean_pat).ratio()
                        if score > best:
                            best = score
    elif len(text_tokens) < len(pat_tokens):
        # Fallback for glued multi-word OCR like "SavasMetini"
        glued_pat = clean_pat.replace(" ", "")
        glued_text = clean_text.replace(" ", "")
        score = difflib.SequenceMatcher(None, glued_text, glued_pat).ratio()
        if score > best:
            best = score

    # Prevent subtype collisions ("Kıskançlık Metini" vs "Karanlık Metini") where shared
    # "Metini" suffix inflates overall SequenceMatcher similarity.
    if not is_generic_metin and len(pat_tokens) >= 2 and _has_metin_token(pat_tokens) and _has_metin_token(text_tokens):
        pat_mods = _modifier_tokens(pat_tokens)
        text_mods = _modifier_tokens(text_tokens)
        if pat_mods and text_mods:
            pat_mod_str = " ".join(pat_mods)
            text_mod_str = " ".join(text_mods)
            mod_sim = difflib.SequenceMatcher(None, text_mod_str, pat_mod_str).ratio()
            # Also allow sliding window over text_mods in case of extra prefix/suffix words
            m_len = len(pat_mods)
            if len(text_mods) > m_len:
                for idx in range(len(text_mods) - m_len + 1):
                    win_str = " ".join(text_mods[idx : idx + m_len])
                    s = difflib.SequenceMatcher(None, win_str, pat_mod_str).ratio()
                    if s > mod_sim:
                        mod_sim = s
            if mod_sim < 0.78:
                best = min(best, mod_sim, 0.70)

    # Guard against inflated score on pure generic "Metin" lookalike with no real Metin token
    if is_generic_metin and best >= 0.72 and len(text_tokens) == 1 and text_tokens[0][0] != "m":
        best = min(best, 0.60)

    return float(max(0.0, min(1.0, best)))


_WILDCARD_PATTERNS = frozenset({"*", "hepsi", "tum canavarlar", "all"})


def match_target_pattern(text: str, pattern: str, *, farm_mode: str = "metin") -> float:
    """Match OCR target text against a rule pattern, honoring farm_mode semantics."""
    norm_text = normalize_tr(text)
    norm_pat = normalize_tr(pattern)
    if not norm_text or not norm_pat:
        return 0.0

    if farm_mode == "monster":
        # Exclude Metin stones when farming monsters unless the rule explicitly asks for Metin.
        if fuzzy_matches_metin(norm_pat, "Metin") < 0.72 and fuzzy_matches_metin(norm_text, "Metin") >= 0.72:
            return 0.0
        if norm_pat in _WILDCARD_PATTERNS:
            return 1.0 if sum(1 for ch in norm_text if ch.isalpha()) >= 2 else 0.0

    return fuzzy_matches_metin(text, pattern)


def parse_target_header(raw: str) -> tuple[int | None, str]:
    """Parse target bar text like 'Lv.15 Savaş Metini %50.5' into (level, clean_name)."""
    if not raw:
        return (None, "")

    text = " ".join(raw.split())
    level: int | None = None

    match = _LEVEL_PREFIX_RE.match(text)
    if match:
        level = int(match.group(1))
        text = text[match.end() :]

    # Repeatedly trim trailing HP percentage or plausible OCR "96.." misread
    prev = None
    while prev != text:
        prev = text
        text = _TRAILING_EXPLICIT_PCT_RE.sub("", text).strip()
        m_num = _TRAILING_NUM_PCT_RE.search(text)
        if m_num:
            try:
                if float(m_num.group(1).replace(",", ".")) <= 100.0:
                    text = text[: m_num.start()].strip()
            except ValueError:
                pass
        m_dec = _TRAILING_BARE_DEC_PCT_RE.search(text)
        if m_dec:
            try:
                if float(m_dec.group(1).replace(",", ".")) <= 100.0:
                    text = text[: m_dec.start()].strip()
            except ValueError:
                pass
        m_96 = _TRAILING_96_PCT_RE.search(text)
        if m_96:
            try:
                if float(m_96.group(1).replace(",", ".")) <= 100.0:
                    text = text[: m_96.start()].strip()
            except ValueError:
                pass
        text = text.rstrip("%|:;- ").strip()

    return (level, " ".join(text.split()))


def parse_coordinates(raw: str) -> tuple[int, int] | None:
    """Parse map coordinate pairs such as '613, 318' or '637;318', rejecting garbage."""
    if not raw:
        return None
    cleaned = raw.strip().rstrip(".")
    if not cleaned or _HAS_LETTER_RE.search(cleaned):
        return None
    match = _COORDS_FULL_RE.match(cleaned)
    if not match:
        return None
    x = int(match.group(1))
    y = int(match.group(2))
    if not (0 <= x <= 9999 and 0 <= y <= 9999):
        return None
    return (x, y)


def _upscale_bicubic(img: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return img
    return cv2.resize(img, None, fx=float(scale), fy=float(scale), interpolation=cv2.INTER_CUBIC)


def _ensure_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    if crop_bgr.ndim == 2:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    if crop_bgr.ndim == 3 and crop_bgr.shape[2] == 4:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGRA2BGR)
    return crop_bgr


def preprocess_white_text(crop_bgr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Upscale and binarize bright white text to black (0) on white (255)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.empty((0, 0), dtype=np.uint8)
    bgr = _ensure_bgr(crop_bgr)
    up = _upscale_bicubic(bgr, scale)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    min_rgb = np.min(up, axis=2)
    max_rgb = np.max(up, axis=2)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    mask = ((sat <= 60) & (val >= 185)) | ((min_rgb >= 180) & ((max_rgb - min_rgb) <= 55))
    out = np.full(mask.shape, 255, dtype=np.uint8)
    out[mask] = 0
    return out


def preprocess_nameplate_text(crop_bgr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Upscale and binarize gold nameplate text to black (0) on white (255)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.empty((0, 0), dtype=np.uint8)
    bgr = _ensure_bgr(crop_bgr)
    up = _upscale_bicubic(bgr, scale)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([14, 65, 145], dtype=np.uint8), np.array([28, 195, 255], dtype=np.uint8))
    out = np.full(mask.shape, 255, dtype=np.uint8)
    out[mask > 0] = 0
    return out


class _WinOCRWorker:
    """Persistent WinOCR PowerShell subprocess with deadlock-safe stdout/stderr reader threads."""

    def __init__(self, timeout_sec: float = 1.5, cold_start_timeout_sec: float = 6.0) -> None:
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.cold_start_timeout_sec = max(self.timeout_sec, float(cold_start_timeout_sec))
        self.proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._warm = False

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _drain_stdout(self, proc: subprocess.Popen[str], out_q: queue.Queue[str | None]) -> None:
        stream = proc.stdout
        if stream is None:
            out_q.put(None)
            return
        try:
            for line in iter(stream.readline, ""):
                out_q.put(line)
        except Exception:
            pass
        finally:
            out_q.put(None)

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            for line in iter(stream.readline, ""):
                cleaned = line.strip()
                if cleaned:
                    logger.debug("WinOCR stderr: %s", cleaned)
        except Exception:
            pass

    def start(self) -> bool:
        if self.is_alive():
            return True
        self.stop()
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    _WINOCR_PS_SCRIPT,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            out_q: queue.Queue[str | None] = queue.Queue()
            t_out = threading.Thread(target=self._drain_stdout, args=(proc, out_q), daemon=True)
            t_err = threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True)
            t_out.start()
            t_err.start()
            self.proc = proc
            self._stdout_queue = out_q
            self._stdout_thread = t_out
            self._stderr_thread = t_err
            self._warm = False
            return True
        except Exception as exc:
            logger.warning("Failed to start WinOCR PowerShell worker: %s", exc)
            self.stop()
            return False

    def request(self, payload: str) -> str:
        if not self.start() or self.proc is None or self.proc.stdin is None or self._stdout_queue is None:
            return ""
        proc = self.proc
        out_q = self._stdout_queue
        wait_timeout = self.timeout_sec if self._warm else self.cold_start_timeout_sec
        try:
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            logger.warning("WinOCR worker write error, restarting worker: %s", exc)
            self.stop()
            return ""

        try:
            line = out_q.get(timeout=wait_timeout)
        except queue.Empty:
            logger.warning(
                "WinOCR worker timed out after %.2fs; killing hung subprocess",
                wait_timeout,
            )
            self.stop()
            return ""

        if line is None or not line:
            logger.warning("WinOCR worker closed stdout (EOF), restarting worker")
            self.stop()
            return ""

        self._warm = True
        return line

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        self._stdout_queue = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._warm = False
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def probe_windows_ocr() -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "error": "Windows gerekli."}
    worker = _WinOCRWorker()
    try:
        response = worker.request('{"cmd":"status"}')
        return json.loads(response) if response else {"ok": False, "error": "OCR işçisi yanıt vermedi."}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        worker.stop()


class DualOCREngine:
    """Fast persistent Windows.Media.Ocr (tr) bridge paired with lazy EasyOCR (tr)."""

    def __init__(
        self,
        use_gpu: bool = False,
        enable_winocr: bool = True,
        temp_dir: Path | None = None,
        timeout_sec: float = 1.5,
        weights_dir: Path | None = None,
    ) -> None:
        del temp_dir  # Kept for API compatibility; WinOCR now communicates purely in-memory.
        self.use_gpu = bool(use_gpu)
        self.enable_winocr = bool(enable_winocr)
        self.weights_dir = weights_dir
        self.timeout_sec = max(0.05, float(timeout_sec))
        self._lock = threading.Lock()
        self._worker = _WinOCRWorker(timeout_sec=self.timeout_sec)
        self._easyocr_reader: Any = None
        self._closed = False

        weak_self = weakref.ref(self)

        def _cleanup() -> None:
            inst = weak_self()
            if inst is not None:
                inst.close()

        self._atexit_cb = _cleanup
        atexit.register(_cleanup)

    @property
    def _winocr_proc(self) -> subprocess.Popen[str] | None:
        return self._worker.proc

    def _start_winocr_locked(self) -> bool:
        if not self.enable_winocr or self._closed:
            return False
        return self._worker.start()

    def _stop_winocr_locked(self) -> None:
        self._worker.stop()

    def _select_auto_mode(self, crop_bgr: np.ndarray) -> Literal["white", "nameplate", "raw"]:
        bgr = _ensure_bgr(crop_bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gold_mask = cv2.inRange(
            hsv,
            np.array([14, 65, 145], dtype=np.uint8),
            np.array([28, 195, 255], dtype=np.uint8),
        )
        min_rgb = np.min(bgr, axis=2)
        max_rgb = np.max(bgr, axis=2)
        white_mask = ((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 185)) | (
            (min_rgb >= 180) & ((max_rgb - min_rgb) <= 55)
        )
        total = max(1, bgr.shape[0] * bgr.shape[1])
        gold_ratio = float(np.count_nonzero(gold_mask)) / total
        white_ratio = float(np.count_nonzero(white_mask)) / total
        if white_ratio >= 0.02 and white_ratio >= gold_ratio * 1.15:
            return "white"
        if gold_ratio >= 0.02:
            return "nameplate"
        if white_ratio >= 0.02:
            return "white"
        return "raw"

    def _prepare_for_winocr(self, crop_bgr: np.ndarray, scale: int, mode: OcrMode) -> np.ndarray:
        resolved: Literal["white", "nameplate", "raw"]
        if mode == "auto":
            resolved = self._select_auto_mode(crop_bgr)
        else:
            resolved = mode

        if resolved == "white":
            img = preprocess_white_text(crop_bgr, scale=scale)
            return cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        if resolved == "nameplate":
            img = preprocess_nameplate_text(crop_bgr, scale=scale)
            return cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        bgr = _ensure_bgr(crop_bgr)
        up = _upscale_bicubic(bgr, scale)
        return cv2.copyMakeBorder(up, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def read_fast(
        self,
        crop_bgr: np.ndarray,
        scale: int = 4,
        mode: OcrMode = "auto",
    ) -> str:
        """Run fast persistent Windows.Media.Ocr (tr) on a BGR crop."""
        if crop_bgr is None or crop_bgr.size == 0 or not self.enable_winocr or self._closed:
            return ""

        prepared = self._prepare_for_winocr(crop_bgr, scale=scale, mode=mode)
        if prepared.size == 0:
            return ""

        ok, encoded = cv2.imencode(".png", prepared)
        if not ok:
            return ""

        b64_png = base64.b64encode(encoded.tobytes()).decode("ascii")
        payload = json.dumps({"png_b64": b64_png}, ensure_ascii=False)

        with self._lock:
            if not self.enable_winocr or self._closed:
                return ""
            line = self._worker.request(payload)
            if not line:
                return ""

            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("WinOCR worker returned invalid JSON: %s", exc)
                if not self._worker.is_alive():
                    self._worker.stop()
                return ""

            if not data.get("ok"):
                logger.warning("WinOCR request failed: %s", data.get("error", "unknown error"))
                return ""
            return " ".join(str(data.get("text", "")).split())

    def _get_easyocr_reader(self) -> Any:
        with self._lock:
            if self._easyocr_reader is None:
                import easyocr

                kwargs = {}
                if self.weights_dir is not None and self.weights_dir.is_dir():
                    kwargs['model_storage_directory'] = str(self.weights_dir)
                self._easyocr_reader = easyocr.Reader(
                    ["tr"],
                    gpu=self.use_gpu,
                    download_enabled=False,
                    **kwargs,
                )
            return self._easyocr_reader

    def read_accurate(self, crop_bgr: np.ndarray, scale: int = 2) -> tuple[str, float]:
        """Run lazy-loaded EasyOCR (tr) without downloading weights."""
        if crop_bgr is None or crop_bgr.size == 0 or self._closed:
            return ("", 0.0)

        bgr = _ensure_bgr(crop_bgr)
        img = _upscale_bicubic(bgr, scale)
        try:
            reader = self._get_easyocr_reader()
            results = reader.readtext(img, detail=1)
        except Exception as exc:
            logger.warning("EasyOCR read_accurate failed: %s", exc)
            return ("", 0.0)

        if not results:
            return ("", 0.0)

        texts: list[str] = []
        confs: list[float] = []
        for item in results:
            if len(item) >= 3:
                txt = str(item[1]).strip()
                if txt:
                    texts.append(txt)
                    confs.append(float(item[2]))
        if not texts:
            return ("", 0.0)
        avg_conf = sum(confs) / len(confs)
        return (" ".join(texts), float(avg_conf))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        with self._lock:
            self._stop_winocr_locked()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
