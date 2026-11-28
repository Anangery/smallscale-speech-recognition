from sklearn import naive_bayes
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from parser import extract_audio, ProcessedData, load_data
from pathlib import Path
import pickle

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data(Path("data/"))

    model = make_pipeline(StandardScaler(), naive_bayes.GaussianNB())
    model.fit(X_train, y_train)


    with open("models/GaussianNB.pkl", "wb") as file:
        pickle.dump(model, file)
