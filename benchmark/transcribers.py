import sys
import tomllib
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from faster_whisper import WhisperModel
from alloia.cerveau import CerveauLlamaCpp
from alloia.ollama_audio import wav_16k

#load model configurations
CONFIG_PATH = Path(__file__).resolve().with_name("config.toml")

with open(CONFIG_PATH, "rb") as f:
    config = tomllib.load(f)


class GemmaTranscriber:

    def __init__(self):
        self.model = CerveauLlamaCpp(config["gemma"]["server_url"])

        if not self.model.pret():
            raise RuntimeError("Gemma server is not available")

    def transcribe(self, segments):
        texts=[]

        for segment in segments:
            text=self.model.transcrire(wav_16k(segment))
            texts.append(text)

        return " ".join(texts)


class WhisperTranscriber:

    def __init__(self):
        self.model=WhisperModel(config["whisper"]["model_size"],
                                device=config["whisper"]["device"],
                                compute_type=config["whisper"]["compute_type"])

        #support forced or automatic language detection
        language=config["whisper"]["language"]
        self.language=None if language=="auto" else language

    def transcribe(self, segments):
        texts = []

        for segment in segments:
            results, _=self.model.transcribe(segment,
                                            language=self.language)

            text= " ".join(s.text.strip() for s in results)
            texts.append(text)

        return " ".join(texts)


#test transcribers independently
if __name__ == "__main__":
    import argparse
    import pandas as pd
    from audio import split_audio

    parser=argparse.ArgumentParser()
    parser.add_argument("model", choices=["gemma", "whisper"])
    args=parser.parse_args()

    df=pd.read_csv("data/pilot_manifest.csv")
    segments, duration=split_audio(df.iloc[0]["audio_path"])

    if args.model== "gemma":
        transcriber= GemmaTranscriber()
    else:
        transcriber= WhisperTranscriber()

    text= transcriber.transcribe(segments)

    print("model:", args.model)
    print("audio duration:", round(duration, 2), "s")
    print("transcribed words:", len(text.split()))