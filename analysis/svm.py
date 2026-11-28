from sklearn import svm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from parser import extract_audio, ProcessedData, load_data
from pathlib import Path
import pickle

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data(Path("data/"))

    model = make_pipeline(StandardScaler(), svm.SVC(kernel="rbf"))
    model.fit(X_train, y_train)


    with open("models/svm_rbf_PAD.pkl", "wb") as file:
        pickle.dump(model, file)
