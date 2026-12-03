## --------------------
##       Imports
## --------------------


## General imports
from pathlib import Path
import cv2 as cv
import pandas as pd
from itertools import product

## Machine learning related imports
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score, confusion_matrix

## Existing function imported
from feature_extraction import FEATURE_COLUMNS


## --------------------
##  Modifiable Values
## --------------------


## Set of values for training
CANDIDATE_C_VALUES = (0.01, 0.1, 1, 10, 100)
CANDIDATE_GAMMA_VALUES = ("scale", 0.001, 0.01, 0.1, 1)
CANDIDATE_CLASS_WEIGHTS = ("balanced", None)

## Path strings
FEATURES_PATH = "Features/features.csv"
SPLITS_PATH = "Features/splits.csv"
RESULTS_FOLDER = "SVM Results"


## --------------------
##   Preparing Data
## --------------------


## Create table that joins features and splits
def loadLabelledFeatures():
    ## Read CSVs
    features = pd.read_csv(FEATURES_PATH, dtype = {"image_id": str})
    splits = pd.read_csv(SPLITS_PATH, dtype = {"image_id": str})

    ## Merge on image_id and diagnosis
    labelledFeatures = features.merge(splits, on = ["image_id", "diagnosis"], indicator = True, how = "outer", validate = "one_to_one")

    ## Check if merged correctly
    if not labelledFeatures["_merge"].eq("both").all():
        raise ValueError("Some image IDs or diagnoses differ.")

    print("Labelled Features Table Created.")

    return labelledFeatures


## --------------------
##    Model Training
## --------------------


## Trains models and selects best one
def trainSVM(labelledFeatures):
    ## Initialize values
    bestModel = None
    bestAccuracy = -1

    ## Get training features and data
    trainingData = labelledFeatures.loc[labelledFeatures["split"] == "train"] 
    trainingFeatures = trainingData[FEATURE_COLUMNS]
    trainingGrades = trainingData["diagnosis"]

    ## Get validation features and data
    validationData = labelledFeatures.loc[labelledFeatures["split"] == "val"] 
    validationFeatures = validationData[FEATURE_COLUMNS]
    validationGrades = validationData["diagnosis"]

    ## Create candidate settings for iteration
    candidateSettings = product(CANDIDATE_C_VALUES, CANDIDATE_GAMMA_VALUES, CANDIDATE_CLASS_WEIGHTS)

    ## Test different models
    for cValue, gammaValue, classWeight in candidateSettings:
        ## Create candidate model with current c value, gamma value, class weight settings and fit with data
        candidateModel = make_pipeline(StandardScaler(), SVC(kernel = "rbf", C = cValue, gamma = gammaValue, class_weight = classWeight))
        candidateModel.fit(trainingFeatures, trainingGrades)
        
        ## Predict validation grades, then get score and accuracy
        predictedGrades = candidateModel.predict(validationFeatures)
        
        validationScore = f1_score(validationGrades, predictedGrades, labels = range(5), average = "macro", zero_division = 0)
        validationAccuracy = accuracy_score(validationGrades, predictedGrades)

        ## Update values when better model is found
        if validationAccuracy > bestAccuracy:
            bestScore = validationScore
            bestModel = candidateModel
            bestAccuracy = validationAccuracy

    ## Print selected model
    print(f"Selected C = {bestModel.named_steps['svc'].C}")
    print(f"Selected Gamma = {bestModel.named_steps['svc'].gamma}")
    print(f"Selected Class Weight = {bestModel.named_steps['svc'].class_weight}")
    print(f"Validation F1 Score = {bestScore}")
    print(f"Validation Accuracy = {bestAccuracy}")

    return bestModel


## --------------------
##    Model Testing
## --------------------


## Predict grade results for testing images
def predictTestImages(model, labelledFeatures):
    ## Get testing features and data
    testingData = labelledFeatures.loc[labelledFeatures["split"] == "test"] 
    testingFeatures = testingData[FEATURE_COLUMNS]
    testingGrades = testingData["diagnosis"]

    if testingData.empty:
        raise ValueError("No test data.")

    ## Predict new values
    predictedGrades = model.predict(testingFeatures)

    ## Create testing predictions, set values and export to csv
    testingPredictions = testingData[["image_id"]].copy()
    testingPredictions["svm_diagnosis"] = predictedGrades
    testingPredictions["actual_diagnosis"] = testingGrades

    testingPredictions.to_csv(f"{RESULTS_FOLDER}/testing_predictions.csv", index = False)

    ## Calculate test metrics
    testAccuracy = accuracy_score(testingGrades, predictedGrades)
    testF1 = f1_score(testingGrades, predictedGrades, labels = range(5), average = "macro", zero_division = 0)
    testPrecision = precision_score(testingGrades, predictedGrades, labels=range(5), average="macro", zero_division=0)
    testRecall = recall_score(testingGrades, predictedGrades, labels=range(5), average="macro", zero_division=0)
    testKappa = cohen_kappa_score(testingGrades, predictedGrades, labels=range(5), weights="quadratic")
    testMatrix = confusion_matrix(testingGrades, predictedGrades, labels = range(5))

    ## Print resuilts and path
    print("Number of test images: ", len(testingData))
    print(f"Test Accuracy = {testAccuracy}")
    print(f"Test F1 Score = {testF1}")
    print(f"Test Recall Score = {testRecall}")
    print(f"Test Precision Score = {testPrecision}")
    print(f"Test Quadratic Weighted Kappa = ", testKappa)
    
    print("Confusion Matrix (rows = actual, columns = prediction): ")
    print(testMatrix)


    print(f"Predictions saved to {RESULTS_FOLDER}/testing_predictions.csv.")

    return None


## --------------------
##    Main Function
## --------------------


## Create main function
def main():
    ## Create results folder
    Path(RESULTS_FOLDER).mkdir(exist_ok = True)

    ## Label features and train model
    print("Creating Labelled Feature Table...")
    labelledFeatures = loadLabelledFeatures()
    
    print("Selecting Model...")
    model = trainSVM(labelledFeatures)

    ## Predict for test images
    print("Getting Test Predictions...")
    predictTestImages(model, labelledFeatures)

    return None

## Run main when file executed
if __name__ == "__main__":
    main()