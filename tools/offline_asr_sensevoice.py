import argparse
import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort


FFMPEG = Path(r"C:\Users\浅情人不知丶\AppData\Local\JianyingPro\Apps\8.0.0.12847\ffmpeg.exe")
MODEL = Path(r"e:\hmsfc\hitch\hitch\asr_sense_voice_codec.onnx")
TOKENS = Path(r"e:\hmsfc\hitch\hitch\asr_tokens.txt")

# These enum indices are inferred from the local Quark-player SenseVoice build.
LANG_IDS = {
    "zh": 5,
    "en": 4,
    "ja": 13,
    "ko": 14,
    "yue": 7,
}

TEXT_NORM_IDS = {
    "with_itn": 0,
    "without_itn": 1,
}


def load_tokens(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        token, idx = line.rsplit(" ", 1)
        mapping[int(idx)] = token
    return mapping


def decode_audio(src: Path, start: float | None, duration: float | None, sample_rate: int = 16000) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    cmd = [str(FFMPEG), "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(sample_rate), "-vn", "-c:a", "pcm_s16le", str(wav_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    wav_path.unlink(missing_ok=True)
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)


def build_mel_filter(sr: int, n_fft: int, n_mels: int = 80, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    if fmax is None:
        fmax = sr / 2
    mel_min = hz_to_mel(np.array([fmin]))[0]
    mel_max = hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fbanks = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for j in range(left, center):
            fbanks[i - 1, j] = (j - left) / (center - left)
        for j in range(center, right):
            fbanks[i - 1, j] = (right - j) / (right - center)
    return fbanks


def fbank(audio: np.ndarray, sr: int = 16000, n_mels: int = 80) -> np.ndarray:
    win_length = int(sr * 0.025)
    hop_length = int(sr * 0.010)
    n_fft = 512
    if audio.shape[0] < win_length:
        audio = np.pad(audio, (0, win_length - audio.shape[0]))
    num_frames = 1 + int(math.floor((audio.shape[0] - win_length) / hop_length))
    frames = np.stack(
        [audio[i * hop_length : i * hop_length + win_length] for i in range(num_frames)],
        axis=0,
    )
    frames = frames * np.hamming(win_length)[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = np.abs(spec) ** 2
    mel = power @ build_mel_filter(sr, n_fft, n_mels=n_mels).T
    mel = np.maximum(mel, 1e-10)
    return np.log(mel).astype(np.float32)


def apply_lfr(features: np.ndarray, m: int = 7, n: int = 6) -> np.ndarray:
    total, dim = features.shape
    out = []
    for i in range(0, total, n):
        frame = features[i : i + m]
        if frame.shape[0] < m:
            frame = np.concatenate([frame, np.repeat(frame[-1:, :], m - frame.shape[0], axis=0)], axis=0)
        out.append(frame.reshape(dim * m))
    return np.stack(out, axis=0).astype(np.float32)


def ctc_collapse(ids: np.ndarray, blank_id: int = 0) -> list[int]:
    out: list[int] = []
    prev = None
    for idx in ids.tolist():
        if idx == blank_id:
            prev = idx
            continue
        if idx != prev:
            out.append(idx)
        prev = idx
    return out


def decode_tokens(token_ids: list[int], token_map: dict[int, str]) -> str:
    text = "".join(token_map.get(tid, "") for tid in token_ids)
    text = re.sub(r"<\|.*?\|>", "", text)
    text = text.replace("\u2581", " ")
    text = text.replace("</s>", "").replace("<s>", "").replace("<unk>", "")
    return re.sub(r"\s+", " ", text).strip()


def resolve_enum(value: str, mapping: dict[str, int]) -> int:
    if value in mapping:
        return mapping[value]
    return int(value)


def build_session() -> ort.InferenceSession:
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def transcribe_with_session(
    sess: ort.InferenceSession,
    token_map: dict[int, str],
    src: Path,
    start: float | None,
    duration: float | None,
    language: str,
    text_norm: str,
) -> str:
    audio = decode_audio(src, start, duration)
    feats = apply_lfr(fbank(audio))
    outputs = sess.run(
        ["sensevoice_ctc_logits"],
        {
            "x": feats[None, :, :],
            "x_length": np.array([feats.shape[0]], dtype=np.int32),
            "language": np.array([resolve_enum(language, LANG_IDS)], dtype=np.int32),
            "text_norm": np.array([resolve_enum(text_norm, TEXT_NORM_IDS)], dtype=np.int32),
        },
    )[0]
    token_ids = ctc_collapse(outputs.astype(np.int64).reshape(-1))
    return decode_tokens(token_ids, token_map)


def transcribe(src: Path, start: float | None, duration: float | None, language: str, text_norm: str) -> str:
    sess = build_session()
    token_map = load_tokens(TOKENS)
    return transcribe_with_session(sess, token_map, src, start, duration, language, text_norm)


def format_ts(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def looks_meaningful(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped == ".":
        return False
    if len(stripped) <= 2 and not re.search(r"[\u4e00-\u9fffA-Za-z]{2,}", stripped):
        return False
    if re.fullmatch(r"[.。嗯啊哦呃그아단뭐YeahOKThe ]+", stripped, flags=re.IGNORECASE):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--start", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--text-norm", default="with_itn")
    parser.add_argument("--chunk-seconds", type=float)
    parser.add_argument("--until", type=float)
    parser.add_argument("--output")
    args = parser.parse_args()

    src = Path(args.audio)
    if args.chunk_seconds:
        sess = build_session()
        token_map = load_tokens(TOKENS)
        start = args.start or 0.0
        until = args.until if args.until is not None else (start + args.duration if args.duration is not None else None)
        if until is None:
            raise SystemExit("--until or --duration is required when --chunk-seconds is used")
        lines = []
        current = start
        while current < until:
            chunk = min(args.chunk_seconds, until - current)
            text = transcribe_with_session(sess, token_map, src, current, chunk, args.language, args.text_norm)
            if looks_meaningful(text):
                lines.append(f"[{format_ts(current)}-{format_ts(current + chunk)}] {text}")
            current += args.chunk_seconds
        output = "\n".join(lines)
        if args.output:
            Path(args.output).write_text(output, encoding="utf-8")
        else:
            print(output)
        return

    print(transcribe(src, args.start, args.duration, args.language, args.text_norm))


if __name__ == "__main__":
    main()
