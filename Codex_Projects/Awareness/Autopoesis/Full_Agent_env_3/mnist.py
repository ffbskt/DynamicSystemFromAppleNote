import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pickle
import matplotlib.pyplot as plt

def save_mnist(X, y, name=r'C:\Users\Denis\PycharmProjects\AI8isomorph\venv\Awareness\Autopoesis\mnist'):
    mnist = fetch_openml('mnist_784', as_frame=False, cache=False)
    with open(f'{name}_X.pkl', 'wb') as f:
        pickle.dump(X, f)
    with open(f'{name}_y.pkl', 'wb') as f:
        pickle.dump(y, f)

def load_mnist(n_samples=10000, split=None,
               name=r'C:\Users\Denis\PycharmProjects\AI8isomorph\venv\Awareness\Autopoesis\mnist',
               transform_binary=False):
    # split = 0.25 train test split
    with open(f'{name}_X.pkl', 'rb') as f:
        X = pickle.load(f)
    with open(f'{name}_y.pkl', 'rb') as f:
        y = pickle.load(f)
    if n_samples:
        X = X[:n_samples]
        y = y[:n_samples]
    if transform_binary:
        X = (X > 0.5).astype('int')
    if split:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split, random_state=42)
        return X_train, X_test, y_train, y_test
    return X, y

def plot_example(X, y):
    """Plot the first 5 images and their labels in a row."""
    for i, (img, y) in enumerate(zip(X[:5].reshape(5, 28, 28), y[:5])):
        plt.subplot(151 + i)
        img = downsample_by_averaging(img, k_compression=4)
        plt.imshow(img)
        plt.xticks([])
        plt.yticks([])
        plt.title(y)
    plt.show()


def get_samples(X, y, samples=[1,2]):
    newX = []
    newy = []
    for i in range(len(X)):
        if y[i] in samples:
            newX.append(X[i])
            newy.append(y[i])
    return np.array(newX), np.array(newy)


def downsample_by_averaging(image, k_compression=2):
    # Ensure the image dimensions are even
    rows, cols = image.shape
    rows = rows - rows % k_compression
    cols = cols - cols % k_compression
    image = image[:rows, :cols]

    # Reshape and average
    compressed_image = image.reshape(rows // k_compression, k_compression, cols // k_compression, k_compression).mean(axis=(1, 3))
    return compressed_image

def downsample(samples, k_compression=2):
    new_samples = np.zeros((samples.shape[0], 1, samples.shape[2]//k_compression, samples.shape[3]//k_compression))
    for i in range(samples.shape[0]):
        sample = samples[i][0]
        sample = downsample_by_averaging(sample, k_compression=k_compression)
        new_samples[i][0] = (sample > 0.5).astype('int')
    return new_samples


if __name__ == '__main__':

    X_train, X_test, y_train, y_test = load_mnist(1000, split=0.25, transform_binary=True)
    X_train, y_train = get_samples(X_train, y_train, samples=[0, 1])
    print(X_train.shape, X_train[0][320:324])
    plot_example(X_train, y_train)

