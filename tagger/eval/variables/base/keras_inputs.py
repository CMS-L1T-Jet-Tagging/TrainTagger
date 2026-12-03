"""Input names of a Keras model, in Keras 2 and Keras 3.

Plain functions: no evaluation run, everything is passed as arguments.
"""


def input_names(model) -> list[str]:
    """Names of a functional model's inputs, in ``model.inputs`` order.

    Keras 2 has ``model.input_names``; Keras 3 keeps the name on the
    input layer that made each input tensor.
    """
    names = getattr(model, "input_names", None)
    if names:
        return list(names)
    out = []
    for tensor in model.inputs:
        history = tensor._keras_history
        layer = getattr(history, "operation", None) or history.layer
        out.append(layer.name)
    return out
