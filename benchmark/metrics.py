import re
import unicodedata
import jiwer


def normalize(text):
    text=unicodedata.normalize("NFC", text)
    text=text.lower()
    text=text.replace("[disfluency]", "")
    text=re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


def evaluate(reference, prediction, processing_time, audio_duration):
    reference=normalize(reference)
    prediction=normalize(prediction)

    word_results=jiwer.process_words(reference, prediction)
    char_results=jiwer.process_characters(reference, prediction)

    return {
        "wer": word_results.wer,
        "cer": char_results.cer,
        "rtf": processing_time/audio_duration,

        "substitutions": word_results.substitutions,
        "deletions": word_results.deletions,
        "insertions": word_results.insertions,

        "reference_words": len(reference.split()),
        "reference_chars": len(reference),
        "char_errors": (char_results.substitutions
                        + char_results.deletions
                        + char_results.insertions)
    }

#test evaluation metrics
if __name__ == "__main__":

    reference="Bonjour, je découpe du bois."
    prediction="Bonjour, je découpe le bois."

    results=evaluate(reference, prediction, 1.5, 10)

    print(f"WER: {results['wer']:.2%}")
    print(f"CER: {results['cer']:.2%}")
    print(f"RTF: {results['rtf']:.3f}")
    print("Substitutions:", results["substitutions"])
    print("Deletions:", results["deletions"])
    print("Insertions:", results["insertions"])