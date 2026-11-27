from analysis.parser import ProcessedData, extract_audio
from pathlib import Path


def main() -> None:
    audio_data = extract_audio(data_folder=Path("data/"), max_files=3)





if __name__ == "__main__":
    main()
