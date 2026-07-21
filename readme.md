# Is this cancerous?
This is an AI-powered open-sourced project that detects whether a tumour is cancerous with an ≃97.5% accuracy. I have been practicing AI and thought it might be useful for the wider world. I have left a small guide here. If you find any issues or wish to contact me for any particular reason, please feel free to e-mail me at lucas.santi.aguirre@gmail.com
## Important Before starting
- Replace the values (indicated by ##) to your liking.
## Values
dataset = read_csv("cancer_results.csv") # The name of the input csv file in which both features and results are included.

features = dataset.drop(columns=["diagnosis(1=m, 0=b)"]) # Modify to where the features are located in the csv.

diagnosis = dataset["diagnosis(1=m, 0=b)"] # Modify to where the diagnosis is located in the csv.

model.fit(features_train, diagnosis_train, epochs=1000) # Change epochs to the amount of times you wish to train, higher increments may lead to overtraining.
## Functions
#### create_model
Reads the database for the features of the tumour and the diagnosis it was given, then it initializes the model and creates the 3 layers of input, hidden and output with the sigmoid function to link the input with an output of either 0 or 1. Then, it compiles the model and returns it.
#### train_model
Trains the model on the data given, by default it does so 1000 times but this can be changed to better the results.
#### evaluate_model
It evaluates the model on the tests given, which is just basically the input and output data. Using this, a company is able to input their own values and determine whether a tumour is cancerous or not with the accuracy listed. I have found the accuracye varies between 94-98% but this model may easily be paired with other ones as to decrease the chances exponentially due to their multiplicative nature.

Props to A. Eubanks for providing the database used in this model.