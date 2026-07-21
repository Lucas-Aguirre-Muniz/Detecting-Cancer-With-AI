from pandas import read_csv
from sklearn.model_selection import train_test_split
from tensorflow import keras
def main():
    model, training_set_1, test_set_1, training_set_2, test_set_2  = create_model()
    trained_model = train_model(model, training_set_1, training_set_2)
    evaluate_model(trained_model, test_set_1, test_set_2)

def create_model():
    # Dataset from which the ai takes both features of the tumour and the diagnosis of the patient
    dataset = read_csv("cancer_results.csv") ##
    features = dataset.drop(columns=["diagnosis(1=m, 0=b)"]) ##
    diagnosis = dataset["diagnosis(1=m, 0=b)"] ##
    # Storing the training and testing sets to avoid modifying the data we are using
    features_train, features_test, diagnosis_train, diagnosis_test = train_test_split(features, diagnosis, test_size=0.2)
    # Initializing the model
    model = keras.models.Sequential()
    # Creating 256 initial modules at, 256 hidden ones and 1 final one as to allow for neuroplasticity
    model.add(keras.layers.Dense(256, input_shape=(features_train.shape[1],), activation="sigmoid"))
    model.add(keras.layers.Dense(256, activation="sigmoid"))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    # Choosing the optimizer, loss formula and tuning for accuracy rather than speed
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model, features_train, features_test, diagnosis_train, diagnosis_test
def train_model(model, features_train, diagnosis_train):
    # Training the model
    model.fit(features_train, diagnosis_train, epochs=1000) ##
    return model
def evaluate_model(model, features_test, diagnosis_test):
    # Evaluating the model on the tests we have created
    model.evaluate(features_test, diagnosis_test)
main()

