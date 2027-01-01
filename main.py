from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

train_data_path = "train_data.csv"
test_data_path = "test_data.csv"

train_data = pd.read_csv(train_data_path)
test_data = pd.read_csv(test_data_path)

features = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]

X = train_data[features]
y = train_data.Class

tree_model = RandomForestClassifier(n_estimators=100, random_state=1)
tree_model.fit(X, y)

test_X = test_data[features]
prediction = tree_model.predict(test_X)

output = pd.DataFrame({"subtaskID": 1, 
                       "datapointID": test_data.datapointID, 
                       "answer": prediction})

output.to_csv("submission.csv")