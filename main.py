from tkinter import *
from tkinter import ttk
import pickle
from pathlib import Path
from analysis.parser import ProcessedData, extract_audio, summarise, pad_audio
import numpy as np

import pyaudio
import wave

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



def main() -> None:
    root = Tk()
    frm = ttk.Frame(root, padding=10)
    frm.grid()
    ttk.Label(frm, text="Hello World!").grid(column=0, row=0)
    ttk.Button(frm, text="Record", command=record_audio).grid(column=0, row=1)
    ttk.Button(frm, text="Process", command=root.destroy).grid(column=0, row=2)
    root.mainloop()


    with open("models/MLPC_PAD.pkl", 'rb') as file:
        model = pickle.load(file)
    
    data = extract_audio(Path("test"))
    padded_data = (pad_audio(data["test/output.wav"][0]), 16_000)
    processed = ProcessedData(padded_data, Path("test/output.wav"))
    processed.frame_size = 50
    processed.overlap = 0.5

    print(model.predict(processed.processed_data[:,:14].flatten().reshape(1, -1))[0])




if __name__ == "__main__":
    main()
