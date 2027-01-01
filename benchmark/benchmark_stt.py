import argparse
import time
import tomllib
from pathlib import Path

import pandas as pd

from audio import split_audio
from transcribers import GemmaTranscriber, WhisperTranscriber
from metrics import evaluate

#load benchmark configuration
ROOT=Path(__file__).resolve().parent

with open(ROOT / "config.toml", "rb") as f:
    config=tomllib.load(f)


def run_benchmark(model_name, dataset_name):

    #load dataset
    manifest=ROOT/config["benchmark"][f"{dataset_name}_manifest"]
    df=pd.read_csv(manifest, keep_default_na=False)

    #init model
    if model_name=="gemma":
        transcriber=GemmaTranscriber()
    else:
        transcriber=WhisperTranscriber()

    #warmup
    warmup_path=ROOT / config["benchmark"]["warmup_audio"]
    warmup_segments, _=split_audio(warmup_path)

    transcriber.transcribe(warmup_segments[:1])

    #prep output directory
    output_dir=ROOT/config["benchmark"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file=output_dir/f"{model_name}_{dataset_name}.csv"

    results=[]

    #run benchmark
    for i, row in enumerate(df.itertuples(index=False), 1):

        try:
            #audio preprocessing
            start=time.perf_counter()
            segments, duration=split_audio(ROOT / row.audio_path)
            preprocessing_time=time.perf_counter() - start

            #transcription
            start=time.perf_counter()
            prediction=transcriber.transcribe(segments)
            processing_time=time.perf_counter() - start

            #evaluation
            scores=evaluate(row.transcription,
                            prediction,
                            processing_time,
                            duration)

            results.append({"audio_id": row.audio_id,
                "model": model_name,
                "duration_s": duration,
                "num_segments": len(segments),
                "preprocessing_time_s": preprocessing_time,
                "processing_time_s": processing_time,
                "reference": row.transcription,
                "prediction": prediction,
                "status": "success",
                **scores})

            print(
                f"[{i}/{len(df)}] "
                f"WER: {scores['wer']:.2%} | "
                f"RTF: {scores['rtf']:.3f}")

        except Exception as error:
            print(f"[{i}/{len(df)}] Failed: {error}")

            results.append({
                "audio_id": row.audio_id,
                "model": model_name,
                "status": "error",
                "error": str(error)})

        #save progress after each recording
        pd.DataFrame(results).to_csv(output_file, index=False)

    #agg results
    results_df=pd.DataFrame(results)
    valid =results_df[results_df["status"] == "success"]

    if valid.empty:
        print("No successful evaluations.")
        return

    total_errors= (
        valid["substitutions"].sum()
        + valid["deletions"].sum()
        + valid["insertions"].sum())

    global_wer=total_errors / valid["reference_words"].sum()

    global_cer=(
        valid["char_errors"].sum()
        / valid["reference_chars"].sum())

    global_rtf =(
        valid["processing_time_s"].sum()
        / valid["duration_s"].sum())

    print("\n--- Benchmark summary ---")
    print("model:", model_name)
    print("Successful recordings:", len(valid))
    print("Failed recordings:", len(df) - len(valid))
    print(f"Global WER: {global_wer:.2%}")
    print(f"Global CER: {global_cer:.2%}")
    print(f"global RTF: {global_rtf:.3f}")
    print("Results saved to:", output_file)


if __name__ == "__main__":

    parser=argparse.ArgumentParser()

    parser.add_argument("model", choices=["gemma", "whisper"])

    parser.add_argument(
        "--dataset",
        choices=["pilot", "full"],
        default="pilot")

    args=parser.parse_args()

    run_benchmark(args.model, args.dataset)