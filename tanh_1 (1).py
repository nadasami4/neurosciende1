import numpy as np

# -----------------------------
# Activation Function
# -----------------------------
def tanh(x):
    """
    Hyperbolic tangent activation function
    """
    return np.tanh(x)


# -----------------------------
# Neuron Model
# -----------------------------
class Neuron:
    def __init__(self, num_inputs, bias):
        """
        Biological analogy:
        - weights  -> synaptic strengths
        - bias    -> firing threshold
        """
        self.weights = np.random.uniform(-0.5, 0.5, num_inputs)
        self.bias = bias

    def forward(self, inputs):
        """
        Forward propagation for a single neuron
        """
        z = np.dot(inputs, self.weights) + self.bias
        output = tanh(z)
        return output


# -----------------------------
# Simple Neural Network
# (2 inputs -> 1 hidden neuron -> 1 output neuron)
# -----------------------------
class SimpleNeuralNetwork:
    def __init__(self):
        self.hidden_neuron = Neuron(num_inputs=2, bias=0.5)  # b1
        self.output_neuron = Neuron(num_inputs=1, bias=0.7)  # b2

    def forward(self, x):
        """
        Forward pass through the network
        """
        hidden_output = self.hidden_neuron.forward(x)
        final_output = self.output_neuron.forward(
            np.array([hidden_output])
        )
        return hidden_output, final_output


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    np.random.seed(42)  # reproducibility (important academically)

    # Input vector
    x = np.array([0.6, -0.2])

    # Create network
    network = SimpleNeuralNetwork()

    # Forward pass
    hidden_out, output = network.forward(x)

    # Print results
    print("Input:", x)
    print("Hidden neuron output:", hidden_out)
    print("Network output:", output)
