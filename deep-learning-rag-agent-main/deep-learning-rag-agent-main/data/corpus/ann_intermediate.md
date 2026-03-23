# Artificial Neural Networks (ANN)

## Perceptron and Basic Neuron

Artificial Neural Networks are computational models inspired by biological neurons in the human brain. The simplest neural unit is the perceptron. A perceptron receives multiple input values, multiplies each input by a corresponding weight, adds a bias term, and passes the result through an activation function. This produces an output that represents the neuron’s decision. Perceptrons can perform binary classification when the data is linearly separable. Although simple, the perceptron introduced the fundamental idea of learning weights from data. In modern neural networks, many neurons are organized into layers. Each neuron learns to detect patterns in the input data. When these neurons work together in multiple layers, the network can represent highly complex relationships between inputs and outputs.

## Hidden Layers and Activation Functions

Hidden layers are intermediate layers located between the input and output layers of a neural network. These layers transform input data into more useful internal representations. Without hidden layers and nonlinear activation functions, neural networks would behave like simple linear models regardless of depth. Activation functions introduce nonlinearity into the model, enabling it to learn complex patterns. Common activation functions include sigmoid, tanh, and ReLU. The sigmoid function maps outputs between 0 and 1, while tanh maps values between −1 and 1. ReLU, or Rectified Linear Unit, outputs the input directly if it is positive and zero otherwise. Activation functions also influence training dynamics and gradient flow, making them an important design choice when building neural networks.

## Backpropagation and Gradient-Based Learning

Backpropagation is the algorithm used to train artificial neural networks. During the forward pass, the network processes input data and produces predictions. A loss function measures the difference between the predicted output and the actual target value. Backpropagation computes the gradient of the loss with respect to each weight in the network using the chain rule of calculus. These gradients indicate how much each parameter contributed to the prediction error. Optimization algorithms such as stochastic gradient descent update the weights to reduce the loss. By repeatedly adjusting parameters across many training examples, the network gradually learns patterns in the data. Backpropagation is essential because it enables multilayer neural networks to learn complex representations automatically.
