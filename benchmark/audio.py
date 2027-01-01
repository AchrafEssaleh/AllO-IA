import sys
import tomllib
from pathlib import Path

#access Allo IA source code
sys.path.append(str(Path(__file__).resolve().parents[1]))

from faster_whisper import decode_audio
from alloia.phrases import DecoupeurPhrases, DetecteurSilero

#load audio configuration
CONFIG_PATH=Path(__file__).resolve().with_name("config.toml")

with open(CONFIG_PATH, "rb") as f:
    config=tomllib.load(f)["audio"]

MIC_RATE=config["mic_rate"]
CHUNK_SIZE=MIC_RATE * config["chunk_duration_ms"] // 1000
GEMMA_RATE=config["gemma_rate"]
MAX_DURATION=config["max_duration"]
PAUSE_S=config["pause_s"]


def split_audio(audio_path):
    audio=decode_audio(str(audio_path), sampling_rate=MIC_RATE)
    splitter=DecoupeurPhrases(DetecteurSilero(), pause_s=PAUSE_S)

    #VAD segm
    segments=[]

    for start in range(0, len(audio), CHUNK_SIZE):
        segments+=splitter.ajouter(audio[start:start + CHUNK_SIZE])

    last_segment=splitter.terminer()

    if last_segment is not None:
        segments.append(last_segment)

    #enforce the maximum segment duration
    final_segments=[]
    max_samples=MAX_DURATION * GEMMA_RATE

    for segment in segments:
        for start in range(0, len(segment), max_samples):
            final_segments.append(segment[start:start + max_samples])

    return final_segments, len(audio)/MIC_RATE


#test audio preprocessing on the longest pilot recording
if __name__ == "__main__":
    import pandas as pd

    df=pd.read_csv("data/pilot_manifest.csv")
    sample=df.loc[df["duration_s"].idxmax()]

    segments,duration=split_audio(sample["audio_path"])

    print(f"original duration: {duration:.2f} s")
    print(f"number of segments: {len(segments)}")

    for i, segment in enumerate(segments, 1):
        print(f"segment {i}: {len(segment)/GEMMA_RATE:.2f} s")