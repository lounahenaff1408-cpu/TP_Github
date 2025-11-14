# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 11:49:06 2025

@author: louna
"""

def train_model(train_X, train_y, test_X, model):
    """entraine un modele ML de classification et retourne des predictions sur
    le dataset de test"""
    
    print("Training model (version Étudiant A)")

    model.fit(train_X,train_y) 
    prediction=model.predict(test_X)
    return prediction
