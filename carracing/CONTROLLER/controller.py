import numpy as np


class LinearController:
    """
    Controller lineare come nel World Models originale.

    Input:
        state = concat(z_t, h_t)

    Output:
        action = [steering, gas, brake]

    Parametri:
        W: (input_size, action_size)
        b: (action_size,)

    Totale parametri:
        input_size * action_size + action_size
    """

    def __init__(
        self,
        input_size: int = 288,
        action_size: int = 3,
    ):
        self.input_size = input_size
        self.action_size = action_size

        self.weight = np.zeros((input_size, action_size), dtype=np.float32)
        self.bias = np.zeros(action_size, dtype=np.float32)

        self.param_count = input_size * action_size + action_size

    def get_params(self) -> np.ndarray:
        """
        Restituisce tutti i parametri come vettore 1D.
        """
        return np.concatenate([
            self.weight.reshape(-1),
            self.bias.reshape(-1),
        ]).astype(np.float32)

    def set_params(self, params: np.ndarray) -> None:
        """
        Imposta i parametri a partire da un vettore 1D.
        """
        params = np.asarray(params, dtype=np.float32)

        if params.shape[0] != self.param_count:
            raise ValueError(
                f"Expected {self.param_count} parameters, got {params.shape[0]}"
            )

        w_size = self.input_size * self.action_size

        self.weight = params[:w_size].reshape(self.input_size, self.action_size)
        self.bias = params[w_size:w_size + self.action_size]

    def get_action(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float32)

        raw = np.dot(state, self.weight).astype(np.float32) + self.bias.astype(np.float32)

        steering = np.tanh(raw[0]).astype(np.float32)
        gas = ((np.tanh(raw[1]) + 1.0) / 2.0).astype(np.float32)
        brake = ((np.tanh(raw[2]) + 1.0) / 2.0).astype(np.float32)

        action = np.array([steering, gas, brake], dtype=np.float32)

        return action