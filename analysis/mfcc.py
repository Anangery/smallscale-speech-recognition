# TODO: Extract audio, fft power spectrum, met filterbank, log, DCT

import soundfile as sf
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os

def extract_audio(data_folder: Path, extension: str = ".wav", max_files: int = 999_999_999) -> dict:
    """
    Loads the audio files within the folder data_folder using the soundfile package.

    Arguments:
        data_folder: Path;  The folder containing the data. It gets looped through recursively to find the audio files.
        extension: str;     The extension of the audio files that will be extracted. Default: .wav
        max_files: int;     The maximum files per folder the program will run through, to limit the amount of files extracted.
    
    Output:
        audio_files;        Returns a dictionary mapping the file path to a tuple containing the files data.
    """

    audio_files: dict = {}
    i=0
    for path, subdirs, files in os.walk(data_folder):
        for name in files:
            if name.endswith(extension):
                if i >= max_files:
                    break
                audio_files[os.path.join(path, name)] = sf.read(os.path.join(path, name), dtype="float32")
                i+=1
        i=0
    
    return audio_files
    

def frame_and_window(audio_data: np.ndarray, size: int = 20, sampling_rate: int = 16_000, overlap: float = 0.4) -> list:
    """
    Parses an audio file into fragments and applies a window functino (hamming) to each fragment to prep it for an FFT.

    Arguments:
        audio_data: np.ndarray; The parsed audio data to be framed and windowed.
        size: int;              The size of each fragment, in ms.
        sampling_rate: int;     The sampling rate of the audio data.
        overlap: float;         The percentage of overlap with the previous segment.
    
    Output:
        output: list;           Outputs a tuple containing the processed signal data, and the length in seconds
    """
    output = []

    datapoints_per_frame = int(sampling_rate * (size/1000))
    hop = datapoints_per_frame * (1-overlap)

    n_of_frames = int(max(0, (audio_data.size - datapoints_per_frame) // hop + 1))

    window = np.hamming(datapoints_per_frame)

    for i in range(n_of_frames):
        pointer = int(i*hop)
        end = int(pointer + datapoints_per_frame)

        windowed_signal = audio_data[pointer:end] * window

        output.append(windowed_signal)

    return output, len(audio_data) / sampling_rate


def mfcc():
    print("This function does the mfcc thing!!!")



if __name__ == "__main__":
    audio_files = extract_audio(Path("data"), max_files=2)

    data = frame_and_window(audio_files["data/stop/617de221_nohash_0.wav"][0], size=15, sampling_rate=audio_files["data/stop/617de221_nohash_0.wav"][1])[0]

    new_data = [np.abs(np.fft.rfft(frame)) ** 2 for frame in data]

    matrix_data = np.asmatrix(new_data)

    seconds = (len(audio_files["data/stop/617de221_nohash_0.wav"][0])/16_000)

    plt.imshow(np.transpose(matrix_data)[::-1], extent=[0, seconds, 0, 4000], cmap='plasma',
            vmin=0, vmax=100, aspect='auto')
    plt.colorbar()

    plt.savefig("new_spec.png", dpi=150)


