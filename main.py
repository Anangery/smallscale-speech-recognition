import pickle
from pathlib import Path
from analysis.parser import ProcessedData, extract_audio, summarise, pad_audio
import numpy as np
from PyQt6 import QtWidgets, QtCore, uic
import sys

import pyaudio
import wave
import sounddevice as sd

class Recorder(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi("main_window.ui", self)
        self.setStyleSheet(Path("style.qss").read_text())
        
        self.recordFragment.clicked.connect(self.on_record)
        self.startAnalysis.clicked.connect(self.on_analysis)
        
        self.level = 0.0

        self.stream = sd.InputStream(channels=1, samplerate=16000,
                                     blocksize=1024, callback=self.on_audio)
        self.stream.start()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(30)

    def on_audio(self, indata, frames, time, status):
        # runs in the audio thread: don't touch widgets here
        self.level = float(np.sqrt(np.mean(indata**2)))

    def refresh(self):
        db = 20 * np.log10(max(self.level, 1e-6))
        self.audioLevel.setValue(int(np.clip((db + 60) / 60 * 100, 0, 100)))

    def on_record(self):
        self.recordFragment.setEnabled(False)
        record_audio()
        self.recordFragment.setEnabled(True)

    def on_analysis(self):
        self.startAnalysis.setEnabled(False)
        output = analyse_fragment()
        self.output.setPlainText(output)
        self.startAnalysis.setEnabled(True)


def record_audio(sr=16_000, length = 1):
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    audio = pyaudio.PyAudio()
    
    stream = audio.open(format=pyaudio.paInt16, rate=sr, input=True, channels=1, frames_per_buffer=CHUNK)
    print("Recording...")
    frames = []

    for _ in range(sr//CHUNK * 1):
        data = stream.read(CHUNK)
        frames.append(data)

    print("Finished recording")
    
    stream.stop_stream()
    stream.close()
    audio.terminate()

    waveFile = wave.open("test/output.wav", 'wb')
    waveFile.setnchannels(1)
    waveFile.setsampwidth(audio.get_sample_size(FORMAT))
    waveFile.setframerate(sr)
    waveFile.writeframes(b''.join(frames))
    waveFile.close()

    print(f"Audio saved to output.wav")

def analyse_fragment(path=Path("test")):
    with open("models/MLPC_PAD.pkl", 'rb') as f:
        model = pickle.load(f)

    data = extract_audio(path)
    padded_data = (pad_audio(data["test/output.wav"][0]), 16_000)
    processed = ProcessedData(padded_data, Path("test/output.wav"))
    processed.frame_size = 50
    processed.overlap = 0.5

    output = model.predict(processed.processed_data[:,:14].flatten().reshape(1, -1))[0]
    return output



def main() -> None:
    print("hi")
    app = QtWidgets.QApplication(sys.argv)
    w = Recorder(); w.show()
    sys.exit(app.exec())




if __name__ == "__main__":
    main()
