from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import pickle

iris = load_iris()
model = LogisticRegression(max_iter=200)
model.fit(iris.data, iris.target)
pickle.dump(model, open('model.pkl', 'wb')) 