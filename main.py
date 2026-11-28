from tkinter import *
from tkinter import ttk
import pickle
from pathlib import Path
from analysis.parser import ProcessedData, extract_audio, summarise
import numpy as np

def main() -> None:
    root = Tk()
    frm = ttk.Frame(root, padding=10)
    frm.grid()
    ttk.Label(frm, text="Hello World!").grid(column=0, row=0)
    ttk.Button(frm, text="Quit", command=root.destroy).grid(column=1, row=0)
    root.mainloop()

    with open("models/svm_rbf.pkl", 'rb') as file:
        model = pickle.load(file)




if __name__ == "__main__":
    main()
