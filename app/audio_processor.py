import io
import numpy as np
from . import config as cfg


class InvalidAudio(ValueError):
    pass


def decode(body):
    import av
    if not body or len(body) > cfg.MAX_BYTES:
        raise InvalidAudio("Choose an audio file between 1 byte and 32 MiB.")
    count = 0
    parts = []
    def append(frames):
        nonlocal count
        for frame in frames:
            count += frame.samples
            if count > cfg.MAX_SECONDS * cfg.RATE:
                raise InvalidAudio("Recording exceeds the 10-minute limit.")
            parts.append(frame.to_ndarray().reshape(-1))
    try:
        with av.open(io.BytesIO(body), options={"protocol_whitelist":"file,pipe",
                                                "format_whitelist":"wav,mp3,flac,ogg,mov,matroska,webm,aac,aiff"}) as stream:
            if not stream.streams.audio:
                raise InvalidAudio("The file has no audio track.")
            converter = av.AudioResampler(format="fltp", layout="mono", rate=cfg.RATE)
            for frame in stream.decode(audio=0):
                frame.pts = None
                append(converter.resample(frame))
            append(converter.resample(None))
    except InvalidAudio:
        raise
    except (ValueError, OSError, EOFError) as exc:
        raise InvalidAudio("Unable to decode this recording. Try WAV, MP3, M4A, Ogg or WebM.") from exc
    if not count:
        raise InvalidAudio("The recording contains no audio samples.")
    data = np.concatenate(parts)
    if not np.isfinite(data).all():
        raise InvalidAudio("Recording contains invalid audio samples.")
    return data


def chunks(data, seconds):
    size = seconds * cfg.RATE
    for start in range(0, len(data), size):
        yield data[start:start+size], start / cfg.RATE

