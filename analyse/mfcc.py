# TODO: Extract audio, fft power spectrum, mel filterbank, log, DCT

import soundfile as sf
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os

class ProcessedData():
    def __init__(self, audio_data, path):
        self.audio_data = audio_data[0]
        self.sampling_rate = audio_data[1]
        self.label = path[5:]

        self.overlap = 0.7
        self.frame_size = 20

        self.hop = int(self.sampling_rate * (self.frame_size/1000)) * (1-self.overlap)

        self.length_s = audio_data[0].size / self.sampling_rate


    @property
    def procecced_data(self):
        return self.process(self.audio_data)

    @property
    def windowed_data(self):
        return self.frame_and_window()

    @property
    def fft_log_power_transform(self) -> np.ndarray:
        return 10 * np.log10(np.fft.rfft(self.windowed_data).real ** 2)


    # FUNCTIONS 
    def frame_and_window(self) -> list:
        """
        Parses an audio file into fragments and applies a window function (hamming)

        Output:
            output: list;   Outputs a tuple containing the processed signal data, and the length in seconds
        """
        output = []

        datapoints_per_frame = int(self.sampling_rate * (self.frame_size/1000))

        n_of_frames = int(max(0, (self.audio_data.size - datapoints_per_frame) // self.hop))

        window = np.hamming(datapoints_per_frame)

        for i in range(n_of_frames):
            pointer = int(i*self.hop)
            end = int(pointer + datapoints_per_frame)

            windowed_signal = self.audio_data[pointer:end] * window

            output.append(windowed_signal)

        return output

    def process(self, to_process):
        return to_process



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
    


def mfcc():
    print("This function does the mfcc thing!!!")



if __name__ == "__main__":
    audio_files = extract_audio(Path("data"), max_files=2)
    datapoint = "data/stop/617de221_nohash_0.wav"

    audio = ProcessedData(audio_files[datapoint], datapoint)