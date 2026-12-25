import asyncio
from pathlib import Path

import edge_tts
import soundfile as sf

from sentineldesk import config


async def synthesize_wav(text: str, out_path: Path, voice: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_path.with_suffix(".tmp.mp3")

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(tmp_mp3))

    # Convert MP3 -> WAV once so runtime playback has zero decode overhead
    data, sample_rate = sf.read(tmp_mp3)
    sf.write(out_path, data, sample_rate)
    tmp_mp3.unlink(missing_ok=True)
    print(f"Generated: {out_path}")


async def main() -> None:
    await synthesize_wav("Yes sir, How can i help you", config.YES_SIR_WAV, config.TTS_VOICE)
    await synthesize_wav("Is there any work to do?", config.ANY_WORK_WAV, config.TTS_VOICE)


if __name__ == "__main__":
    asyncio.run(main())