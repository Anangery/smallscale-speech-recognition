from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from parser import extract_audio, ProcessedData, load_data
from pathlib import Path
import numpy as np
import pickle

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data(Path("data/"))

    print({np.shape(x) for x in X_train})

    model = make_pipeline(StandardScaler(), MLPClassifier(max_iter=700, verbose=True))
    model.fit(X_train, y_train)


    with open("models/MLPC_PAD.pkl", "wb") as file:
        pickle.dump(model, file)
