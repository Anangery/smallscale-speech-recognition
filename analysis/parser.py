import soundfile as sf
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os
from pyfilterbank.melbank import compute_melmat
from scipy import fftpack
import pickle
from sklearn.model_selection import train_test_split

class ProcessedData():
    def __init__(self, audio_data, path, overlap=0.8, frame_size=20):
        self.audio_data = audio_data[0]
        self.sampling_rate = audio_data[1]
        self.label = Path(path).parent.name


        self.overlap = 0.8
        self.frame_size = 20

        self.hop = round(self.sampling_rate * (self.frame_size/1000)) * (1-self.overlap)
        self.datapoints_per_frame = int(self.sampling_rate * (self.frame_size/1000))
        self.n_of_frames = int(max(0, (self.audio_data.size - self.datapoints_per_frame) // self.hop + 1))

        self.length_s = audio_data[0].size / self.sampling_rate


    @property
    def processed_data(self):
        N_MFCC = 14
        return self.process()[:, :N_MFCC]

    @property
    def windowed_data(self) -> list:
        return self.frame_and_window()

    @property
    def fft_power_transform(self) -> np.ndarray:
        return np.abs(np.fft.rfft(self.windowed_data)) ** 2

    @property
    def mel_filtered_transform(self) -> np.ndarray:
        fft_transform = self.fft_power_transform
        melmat_matrix = compute_melmat(num_fft_bands=(self.datapoints_per_frame // 2 + 1),
                            sample_rate=self.sampling_rate,
                            num_mel_bands=24,
                            freq_min=0,
                            freq_max=self.sampling_rate // 2
        )[0]
        return fft_transform @ melmat_matrix.T

    @property
    def log_mel(self) -> np.matrix:
        return 10 * np.log10(np.maximum(self.mel_filtered_transform, 1e-10))


    # FUNCTIONS 
    def frame_and_window(self) -> list:
        """
        Parses an audio file into fragments and applies a window function (hamming)

        Output:
            output: list;   Outputs a tuple containing the processed signal data, and the length in seconds
        """
        output = []
        

        window = np.hamming(self.datapoints_per_frame)

        for i in range(self.n_of_frames):
            pointer = int(i*self.hop)
            end = int(pointer + self.datapoints_per_frame)

            windowed_signal = self.audio_data[pointer:end] * window

            output.append(windowed_signal)

        return output

    def process(self):
        """
        Processes the data into a computer readable MFCC.

        Output:
            cosine_transfer: np.ndarray;    The final MFCC.
        """

        cosine_transfer = fftpack.dct(self.log_mel)
        return cosine_transfer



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

def pad_audio(audio, target=16_000):
    if len(audio) >= target:
        return audio[:target]
    else:
        return np.pad(audio, (0,target - len(audio)))

def summarise(mfcc):
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])

def load_data(data_folder: Path, test_size: float=0.2, type: str = "padded") -> tuple:
    """
    Loads the data in a way appropriate for an ML model.

    Arguments:
        data: dict;         Data in the format given by the function extract_audio.
        test_size: float;   Amount of data saved for testing. 0.2 by default.

    Output:
        X_train,
        X_test,
        y_train,
        y_test;             Data (X) and annotations (y) split by training and testing.
    """
    X, y = [], []

    # First checks for saved data before loading it
    if os.path.exists(Path("data/parsed_data.pkl")):
        with open("data/parsed_data.pkl", "rb") as file:
            X, y = pickle.load(file)
    else:
        data = extract_audio(data_folder)
        for datapoint_path, datapoint_data in data.items():

            if type == "padded":
                print(datapoint_data[0])
                padded_data = pad_audio(datapoint_data[0]), datapoint_data[1]
                data_processed = ProcessedData(padded_data, datapoint_path)
                data_processed.overlap = 0.5
                data_processed.frame_size = 50

                X.append(data_processed.processed_data[:, :14].flatten())
                y.append(data_processed.label)
            if type == "mean_std":
                data_processed = ProcessedData(datapoint_data, datapoint_path)
                data_processed.overlap = 0.8
                data_processed.frame_size = 20

                X.append(summarise(data_processed.processed_data[:, :14]))
                y.append(data_processed.label)

        with open("data/parsed_data.pkl", "wb") as file:
            pickle.dump((X, y), file)

    
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=50
    )

    return X_train, X_test, y_train, y_test



if __name__ == "__main__":
    audio_files = extract_audio(Path("data"), max_files=2)
    datapoint = "data/yes/617de221_nohash_0.wav"

    audio = ProcessedData(audio_files[datapoint], datapoint)

    new_data = audio.log_mel

    matrix_data = np.asmatrix(new_data)

    seconds = (audio.length_s)

    plt.imshow(np.transpose(matrix_data)[::-1], cmap='magma',
            vmin=0, vmax=50, aspect='auto')
    plt.colorbar()

    plt.savefig("images/hi.png", dpi=150)