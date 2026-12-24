"""Optional local faster-whisper-small interface for recorded audio."""


def transcribe(audio, model_path, language="zh"):
    from faster_whisper import WhisperModel

    if language not in ("zh", "en"):
        raise ValueError("Choose zh or en")
    model = WhisperModel(
        str(model_path),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        num_workers=1,
        local_files_only=True,
    )
    segments, _ = model.transcribe(
        str(audio),
        language=language,
        beam_size=1,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = "".join(segment.text for segment in segments).strip()
    if not text:
        raise ValueError("Empty ASR transcript")
    return text
