import matplotlib.pyplot as plt
import numpy
import collections

import numpy as np

seq = "$$ABCABCABCBABC"

# count letters, and pairs of letters, and triples of letters
counter = collections.Counter(seq)
pairs = collections.Counter(zip(seq, seq[1:]))
triples = collections.Counter(zip(seq, seq[1:], seq[2:]))
print(counter, pairs, triples)
# count probability of each letter, and each pair, and each triple
prob = {x: counter[x] / len(seq) for x in counter}
prob_pairs = {x: pairs[x] / len(seq) for x in pairs}
prob_triples = {x: triples[x] / len(seq) for x in triples}
prob = {p: np.round(v, 2) for p, v in prob.items()}
prob_pairs = {p: np.round(v, 2) for p, v in prob_pairs.items()}
prob_triples = {p: np.round(v, 2) for p, v in prob_triples.items()}
print(prob, prob_pairs, prob_triples)

def replace_letters(text, mapping):
    # Replace each letter in the text with the corresponding letter from the mapping
    return ''.join(mapping.get(char, char) for char in text)

# Example usage:
def open_t(text):
    with open(text, 'r') as file:
        return file.read()
#text = "Certainly! Below is a Python function that takes a text string and a mapping dictionary as arguments. The function will replace each letter in the text with the corresponding letter from the mapping dictionary."
text = open_t('F.py')
text = text.lower()[0:1000]
print(len(set(text)), set(text))# - set(map_dict.keys())
replace = ['a', 's', 'd', 'e', 'f', ' ', 'r', 'l', 'r', 'x', 'u', '.', 'f']


def replace_letters(text, replace):
    # Get the unique set of characters in the text
    unique_chars = set(text)
    mapping = {char: replace[i % len(replace)] for i, char in enumerate(unique_chars)}
    replaced_text = ''.join(mapping.get(char, char) for char in text)
    return replaced_text, mapping


#map = {k: v for k, v in zip(replace, list((set(text) - set(replace)))[:len(replace)])}
text, _map = replace_letters(text, replace)
print(len(set(text)))
print(collections.Counter(text))


# Predict s next or a next.
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
#import random forest classifier and decision tree classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import entropy
from collections import defaultdict


class MyModel:
    def __init__(self):
        self.max_entropy_feature_index = None

    def fit(self, X, y):
        # Calculate entropy for each feature
        entropies = [entropy(X[:, i]) for i in range(X.shape[1])]
        print(entropies)
        print(X)

        # Find the index of the feature with the maximum entropy
        self.max_entropy_feature_index = np.argmax(entropies)

    def predict(self, X):
        # Check if the model has been fitted
        if self.max_entropy_feature_index is None:
            raise Exception("Model has not been fitted yet.")

        # Calculate the probability distribution of the feature with the maximum entropy
        feature_values = X[:, self.max_entropy_feature_index]
        probabilities, _ = np.histogram(feature_values, bins=10, density=True)

        return probabilities

def generate_samples(text, window_size, label='a'):
    X, y = [], []
    for i in range(len(text) - window_size):
        context = text[i:i + window_size]
        target = 1 if text[i + window_size] == label else 0
        X.append(context)
        y.append(target)
    return X, y

# Example usage:
x, y = generate_samples(text, window_size=1)
print(list(zip(x, y)))
matr = np.zeros((len(x), 1 + len(set(text))))
c2ind = {ch: ind for ind, ch in enumerate(set(text))}
for i, (xx, yy) in enumerate(zip(x, y)):
    matr[i, -1] = yy
    for x_ch in xx:
        matr[i, c2ind[x_ch]] = 1

def count_condition_prob(matr): # feuter matrix
    freq_ai_y1 = np.sum(matr[matr[:, -1] == 1], axis=0) # P(Ai=1, Y=1)
    freq_ai_y0 = np.sum(matr[matr[:, -1] == 0], axis=0) # P(Ai=1, Y=0)
    freq_ai_y0[-1] = len(matr[matr[:, -1] == 0])
    freq_ai_y1[-2], freq_ai_y0[-2] = 1, 2
    print("Freq y1\n", freq_ai_y1, '\ny0\n', freq_ai_y0)
    p_ai = (freq_ai_y1 + freq_ai_y0) / len(matr) # P(Ai=1)
    #p_ai[-1] = freq_ai_y1[-1] / len(matr)
    p_ai_y1 = freq_ai_y1 / freq_ai_y1[-1] # P(Ai=1|Y=1)
    p_ai_y0 = freq_ai_y0 / freq_ai_y0[-1] # P(Ai=1|Y=0)
    py1 = freq_ai_y1[-1] / len(matr)
    py0 = freq_ai_y0[-1] / len(matr)
    print("P ai\n", np.round(p_ai, 2), '\nP ai y1\n', np.round(p_ai_y1, 2), '\nP ai y0\n', np.round(p_ai_y0, 2))
    pcond_y1_ai = p_ai_y1 * py1 / p_ai # P(Y=1|Ai=1)
    pcond_y0_ai = p_ai_y0 * py0 / p_ai # P(Y=0|Ai=1)
    return pcond_y1_ai, pcond_y0_ai

print(matr.shape)
pcond_y1_ai, pcond_y0_ai = count_condition_prob(matr[:, -8:])
print('Prob y', np.round(pcond_y1_ai, 2), np.round(pcond_y0_ai, 2))


def count_condition_prob(matr):
    # Calculate P(Y=1) and P(Y=0)
    p_y1 = np.sum(matr[:, -1] == 1) / len(matr)
    p_y0 = np.sum(matr[:, -1] == 0) / len(matr)

    # Calculate P(Ai|Y=1) and P(Ai|Y=0) for each feature Ai
    freq_ai_y1 = np.sum(matr[matr[:, -1] == 1], axis=0)[:-1] / np.sum(matr[:, -1] == 1)
    freq_ai_y0 = np.sum(matr[matr[:, -1] == 0], axis=0)[:-1] / np.sum(matr[:, -1] == 0)

    # Calculate P(Ai) for each feature Ai
    p_ai = np.sum(matr[:, :-1], axis=0) / len(matr)

    # Apply Bayes' Theorem to calculate P(Y=1|Ai) and P(Y=0|Ai)
    pcond_y1_ai = (freq_ai_y1 * p_y1) / p_ai
    pcond_y0_ai = (freq_ai_y0 * p_y0) / p_ai

    print("P(Y=1|Ai):\n", np.round(pcond_y1_ai, 2))
    print("P(Y=0|Ai):\n", np.round(pcond_y0_ai, 2))

    return pcond_y1_ai, pcond_y0_ai

pcond_y1_ai, pcond_y0_ai = count_condition_prob(matr[:, -8:])
print('Prob2 y', np.round(pcond_y1_ai, 2), np.round(pcond_y0_ai, 2))

sum_last_digit_0[-1] = len(matr[matr[:, -1] == 0])
print('Prob y', sum_last_digit_1[-1]/sum_last_digit_0[-1])

# Now count max likelihood for model P(matrx[-1]) = 0.5
p = np.arange(0, 1, 0.01)
#print(p)
def likelihood(p):
    return np.log(p ** sum_last_digit_1[-1] * (1 - p) ** sum_last_digit_0[-1])



plt.plot(p, likelihood(p))
plt.show()


print(sum_last_digit_1, sum_last_digit_0)
# plt.imshow(matr)
# plt.show()
xxx
# X_01 = defaultdict(lambda : [int, int])
# for i in x:
#     newX[i] += 1
# print()

# a = [1,1]
# b = [69, 90]
# c = [15, 45]
# y = [70, 90] # 70 ones
#
# x = np.array([a,b,c, y]).T#/y[0]
# px = x/np.sum(x, axis=0)
# e = np.log(px[0, :-1] ** x[0, :-1] * px[0, -1] ** (x[0, -1] - x[0, :-1]))
# #e = (x[0,:-1]) * np.abs(px[0, :-1] - px[0, -1]) #/ ((x[0, -1] - x[0,:-1]) * px[0, -1])
# print(x, px)
# print(e, (x[0, -1] - x[0,:-1]) * px[0, -1])
# xx

# model = MyModel()
# model.fit(X, y)
# probabilities = model.predict(X)
# print(f"Probabilities of the feature with the maximum entropy: {probabilities}")




def generate_samples(text, window_size, label='a'):
    X, y = [], []
    for i in range(len(text) - window_size):
        context = text[i:i + window_size]
        target = 1 if text[i + window_size] == label else 0
        X.append(context)
        y.append(target)
    return X, y




def encode_samples(samples):
    # One-hot encode the samples. This is a placeholder function.
    # You'll need to implement the actual encoding based on your chosen method.
    return np.array([np.array([ord(char) for char in sample]) for sample in samples])


def find_best_window_size(text, max_window_size, label='a', model_cls=LogisticRegression):
    best_window_size = 1
    best_accuracy = 0
    wind_acc = [[], []]
    for window_size in range(3, max_window_size + 1):
        # Generate samples for the current window size
        X, y = generate_samples(text, window_size)
        X = encode_samples(X)  # Encode samples for model input
        #print(X)
        #c

        # Split the data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train a logistic regression model
        model = model_cls()
        model.fit(X_train, y_train)

        # Evaluate the model
        y_pred = model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        wind_acc[0].append(window_size)
        wind_acc[1].append(accuracy)

        # Update the best window size if the current one is better
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_window_size = window_size

    return best_window_size, best_accuracy, wind_acc

class MyModel():
    def __init__(self):
        pass
    def fit(self, X, y):
        pass
    def predict(self, X):
        pass


# Example usage:

# Logistic regression model
max_window_size = 7  # Define the maximum window size you want to test
best_size, best_acc, wac = find_best_window_size(text, max_window_size)
print(f"The best context window size is {best_size} with an accuracy of {best_acc}")
plt.plot(wac[0], wac[1], label='Logistic Regression')


# Random forest model
best_size, best_acc, wac = find_best_window_size(text, max_window_size, model_cls=RandomForestClassifier)
print(f"The best context window size is {best_size} with an accuracy of {best_acc}")
plt.plot(wac[0], wac[1], label='Random Forest')

# Decision tree model
best_size, best_acc, wac = find_best_window_size(text, max_window_size, model_cls=DecisionTreeClassifier)
print(f"The best context window size is {best_size} with an accuracy of {best_acc}")
plt.plot(wac[0], wac[1], label='Decision Tree')
plt.xlabel('Window size')

plt.legend()
#plt.show()


