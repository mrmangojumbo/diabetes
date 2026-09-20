import pandas as pd
import numpy as np

df = pd.read_csv('C:\\Users\\hjgou\\OneDrive\\Desktop\\Programming\\Python\\data science\\data\\diabetes\\diabetes_prediction_dataset.csv')

#turn text columns into 0s and 1s
df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)

#X is the medical stats (features), y is if they actually got diabetes or not (labels)
X = df_encoded.drop('diabetes', axis=1).values.astype(np.float64)
y = df_encoded['diabetes'].values.astype(np.int64)

#normalize everything so huge numbers like blood sugar don't overpower small numbers like age
X = (X - X.mean(axis=0)) / X.std(axis=0)

#shuffle and split (80% for training, 20% for testing)
np.random.seed(8)
shuffled = np.random.permutation(len(X))
split_point = int(0.8 * len(X))

X_train, X_test = X[shuffled[:split_point]], X[shuffled[split_point:]]
y_train, y_test = y[shuffled[:split_point]], y[shuffled[split_point:]]

#one-hot encode the labels (put them in a range from 0 to 1, like a probability) so we can use softmax and cross-entropy loss
y_train_onehot = np.eye(2)[y_train]
y_test_onehot = np.eye(2)[y_test]

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        #start with tiny random weights so neurons arent homogenous
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
    
    def forward(self, inputs):
        self.inputs = inputs
        #y = mx + c
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        #calculate gradients going backwards
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)


class Activation_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        #zero out gradients where input was zero or negative
        self.dinputs[self.inputs <= 0] = 0


class Activation_Softmax:
    def forward(self, inputs):
        #minus max prevents python from breaking with huge numbers
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        #turn numbers into probabilities that add up to 1 
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities


class Loss:
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        data_loss = np.mean(sample_losses)
        return data_loss


class Loss_CategoricalCrossentropy(Loss):
    def forward(self, y_pred, y_true):
        samples = len(y_pred)
        # clip so we never take log(0) which causes infinite loss
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)
        
        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods


#softmax and loss combined
class Activation_Softmax_Loss_CategoricalCrossentropy:
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossentropy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)
        self.dinputs = dvalues.copy()
        self.dinputs[range(samples), y_true] -= 1
        self.dinputs = self.dinputs / samples


class Optimizer_SGD:
    def __init__(self, learning_rate=0.5):
        self.learning_rate = learning_rate

    def update_params(self, layer):
        #tweak weights and biases in the direction of the gradient to minimize loss
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases -= self.learning_rate * layer.dbiases


def find_accuracy(y_hat, y):
    predictions = np.argmax(y_hat, axis=1)
    if len(y.shape) == 2:
        y = np.argmax(y, axis=1)
    return np.mean(predictions == y)

#setting up the layers
layer1 = Layer_Dense(n_inputs=X_train.shape[1], n_neurons=32)
relu1 = Activation_ReLU()
layer2 = Layer_Dense(n_inputs=32, n_neurons=2)
loss_fn = Activation_Softmax_Loss_CategoricalCrossentropy()
opt = Optimizer_SGD(learning_rate=0.5)

epochs = 101
for epoch in range(epochs):
    #forward pass
    layer1.forward(X_train)
    relu1.forward(layer1.output)
    layer2.forward(relu1.output)
    loss = loss_fn.forward(layer2.output, y_train_onehot)

    acc = find_accuracy(loss_fn.output, y_train_onehot)

    #backpropagation/backward pass
    loss_fn.backward(loss_fn.output, y_train_onehot)
    layer2.backward(loss_fn.dinputs)
    relu1.backward(layer2.dinputs)
    layer1.backward(relu1.dinputs)

    #update to optimal weights
    opt.update_params(layer1)
    opt.update_params(layer2)

    #print progress every 20 steps
    if epoch % 20 == 0:
        print(f"epoch {epoch:3d} -> loss: {loss:.4f} | acc: {acc*100:.2f}%")

# testing on unseen data
layer1.forward(X_test)
relu1.forward(layer1.output)
layer2.forward(relu1.output)
test_loss = loss_fn.forward(layer2.output, y_test_onehot)
test_acc = find_accuracy(loss_fn.output, y_test_onehot)

print(f"Final Test Accuracy: {test_acc*100:.2f}% (Loss: {test_loss:.4f})")