# Small-Scale Speech Recognition

A keyword spotter built from scratch. It takes a one-second recording of a spoken word and says which of six words it was. The audio features (MFCCs) are implemented by hand in NumPy, several classifiers are compared, and the mistakes are analysed phonetically. A small Qt app lets you try it live with your microphone.

Made for the course Python for Linguistics 2 at Leiden University.

## What it does

1. **Feature extraction.** Turns a raw recording into MFCCs (mel-frequency cepstral coefficients), a compact description of the sound. The pipeline is written from scratch in NumPy:
   framing, Hamming window, power spectrum (FFT), mel filterbank, log (dB), DCT-II, and the first 14 coefficients are kept.
   Only the mel filterbank matrix comes from a library (`pyfilterbank`).
2. **Fixed-length features.** Recordings differ in length, so two options are compared:
   - **padded:** zero-pad or cut every clip to 16,000 samples (1 s) and flatten the MFCC grid, which keeps the time axis;
   - **mean/std:** summarise each coefficient over time by its mean and standard deviation (28 numbers), which discards the time axis.
3. **Classification.** k-NN, SVM (RBF and linear kernels), Gaussian Naive Bayes and a small MLP, each with feature scaling (`StandardScaler`), compared on accuracy and confusion matrices.
4. **Error analysis.** Which words get confused, and why, in terms of phonetics.
5. **Live demo.** A Qt window with a level meter, a *Record fragment* button and a *Start analysis* button.

## Data

[Speech Commands](https://huggingface.co/datasets/google/speech_commands) v0.02 (Warden, 2018): about 105,000 one-second recordings of short spoken words by many speakers, licensed CC BY 4.0. It is not included in this repository.

Words used: **go, no, off, stop, up, yes**.

To get the data, download the v0.02 archive and extract it into `data/`:

```
data/
  go/
  no/
  off/
  stop/
  up/
  yes/
  validation_list.txt
  testing_list.txt
```

The dataset ships `validation_list.txt` and `testing_list.txt`, which split by speaker so that no speaker appears in both training and test data. This project does not use them: the models were trained and tested on a random split made with scikit-learn's `train_test_split()`. The same speakers can therefore appear in both training and test data, so the results below are probably optimistic for voices the models have not heard.

## Setup

Requires Python 3.14 or later.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The live demo also needs a working microphone and `sounddevice` (which needs PortAudio) and PyQt6.

## Usage

```
python analysis/parser.py       # load the audio, compute MFCC features, cache them
python analysis/<model>.py      # train one classifier (there is one script per model in analysis/)
python main.py                  # live demo (Qt)
```

Features are cached in `data/` so they are not recomputed on every run. If you change a setting (frame length, overlap, number of coefficients, feature type), delete the cache first.

## Results

Test set: 4,641 clips (20% random split, six words). Accuracy is the proportion of correctly classified test clips.

| Features | Classifier | Test accuracy |
|---|---|---|
| padded (flattened) | MLP | **85.1%** |
| padded (flattened) | SVM (RBF) | 83.1% |
| padded (flattened) | k-NN (k = 11) | 72.7% |
| mean/std | SVM (RBF) | 72.1% |
| mean/std | MLP | 69.6% |
| mean/std | k-NN (k = 11) | 65.6% |
| mean/std | SVM (linear) | 65.2% |
| mean/std | Gaussian Naive Bayes | 57.3% |

Always predicting the most frequent word would give about 17.5%, which is also roughly chance for six words.

The confusion matrices of the models can be seen in `evaluate.ipynb`.

Does keeping the time axis matter? **Yes.** Every padded model beat its mean/std counterpart, by 7 points (k-NN), 11 points (SVM, RBF) and 15 points (MLP).

## Error analysis

All models consistently confuse *no* and *go*. Both have the same vowel /oʊ/ and a voiced onset, so they differ mainly in a short stretch at the start of the word (a velar stop versus an alveolar nasal), which may be hard to pick out from MFCCs. Depending on the speaker, the two can also look very similar in a spectrogram.

To a lesser extent, the models also confuse *up*, *off* and *stop*, which all end in a voiceless consonant (/p/, /f/, /p/). Mostly *off* and *stop* are predicted as *up*, and *up* as *off*. Overall, the errors seem to come from phonetically similar words.

*Yes* is recognised best by every model, probably because of its long /s/, which has a very different spectrum from the other five words.

## Limitations

- Only six words and one-second clips; it is a keyword spotter, not a speech recogniser.
- The results come from a random split, not a speaker-independent one (see Data), so they are probably optimistic for new speakers.
- Microphone level and background noise change the features. The model was trained on Speech Commands recordings, so a very quiet, very loud or noisy microphone can lower accuracy.
- The MFCC implementation has not been compared with `librosa`.

## Project structure

```
analysis/parser.py         loading, framing, MFCCs, feature caching
analysis/<model>.py        classifier training (one script per model)
evaluate.ipynb             confusion matrices of the trained models
main.py                    Qt live demo
main_window.ui             window layout (Qt Designer)
requirements.txt           dependencies
```

## Next steps

- Port the feature extraction to Rust and call it from Python with PyO3 and maturin, then compare speed with the NumPy version.
- Run the same feature extraction on a Raspberry Pi Pico with a microphone.

## Licence

GNU General Public License v3.0 (GPL-3.0). See `LICENSE`. This is required by the GUI library PyQt6, which is itself GPL-3.0.

## Acknowledgements

- P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018 (arXiv:1804.03209).
- `pyfilterbank` for the mel filterbank matrix.