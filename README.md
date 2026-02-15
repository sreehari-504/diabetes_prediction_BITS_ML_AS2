# diabetes_prediction_BITS_ML_AS2
Developed for the purpose of submitting Machine Learning Assignment

## Problem Statement:
This Streamlit application is developed to predict if a person is likely to suffer from diabetes by considering various features such as pregnancies, glucose, blood pressure, skin thickness, insulin, diabetes, pedigree function, age

## Dataset:
The training data contains data of 750 instances and 8 features. It contains the following features: pregnancies, glucose, blood pressure, skin thickness, insulin, diabetes, pedigree function, age

## Models Used:
1.	Logistic Regression
2.	Decision Tree
3.	kNN
4.	Naïve Bayes Gaussian
5.	Random Forest (Ensemble)
6.	XGBoost (Ensemble)

## Evaluation Metrics:
ML Model Name	        Accuracy	AUC     Precision   Recall  F1	    MCC </br>
Logistic Regression	  0.708	    0.813	  0.600	      0.500	  0.545	  0.336</br>
Decision Tree         0.682	    0.636	  0.553	      0.481	  0.515	  0.281</br>
KNN	                  0.753	    0.789	  0.660	      0.611	  0.635	  0.450</br>
Naïve Bayes	          0.701	    0.765	  0.567	      0.630	  0.596	  0.362</br>
Random Forest	        0.779	    0.819	  0.727	      0.593	  0.653	  0.499</br>
XGBoost	              0.760	    0.808	  0.673	      0.611	  0.641	  0.462</br>

## Observations:
ML Model Name        - Observation about model performance</br>
Logistic Regression  - Is it less prone to overfitting and performs well.</br>
Decision Tree        - Has high accuracy but lowest AUC.</br>
kNN                  - Its performance depends on choice of K.</br>
Naïve Bayes          - It assumes feature independence which cannot be considered in case of medical predictions.</br>
Random Forest        - Has higher accuracy, better AUC, higher precision and recall, highest F1 and MCC. Best overall performance in this case.</br>
XGBoost              - Highest accuracy and AUC. Strong precision and recall.</br>

