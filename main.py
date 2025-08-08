import pandas as pd 
import numpy as np 
from sklearn.model.selection import train_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidVectorizer
import joblib

df=pd.read_csv("youtube_comments_dataset.csv")

x=df["COMMENT"]
y=df["SENTIMENT"]

vec=TfidVectorizer(stop_word='english', max_features=1000)

xx=vec.fit_transform(x)
