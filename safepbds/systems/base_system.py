from abc import ABC, abstractmethod


class BaseSystem(ABC):
    """
    Abstract class representing a general system.
    """

    @abstractmethod
    def __init__(self):
        """
        Initialize the system.
        """
        pass

    @abstractmethod
    def step(self):
        """
        Compute the next state of the system given the current state, control input, and time step.
        """
        pass
