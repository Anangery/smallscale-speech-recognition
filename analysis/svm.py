from sklearn import svm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from parser import extract_audio, ProcessedData, load_data
from pathlib import Path
import pickle

def summarise(mfcc):
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])

if __name__ == "__main__":
    data = extract_audio(Path("data/"))
    X_train, X_test, y_train, y_test = load_data(data)

    model = make_pipeline(StandardScaler(), svm.SVC(kernel="linear"))
    model.fit(X_train, y_train)


    with open("models/svm.pkl", "wb") as file:
        pickle.dump(model, file)
