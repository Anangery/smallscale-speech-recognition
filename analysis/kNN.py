from sklearn.neighbors import KNeighborsClassifier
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

    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11))
    model.fit(X_train, y_train)


    with open("models/knn.pkl", "wb") as file:
        pickle.dump(model, file)
