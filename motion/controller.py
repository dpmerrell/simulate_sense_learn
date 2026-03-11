"""
    controller.py
    (c) David Merrell 2026

    A Controller runs the following loop:
    1. `measure`: collect measurements of state from environment
    2. `update`: update internal representation of state
    3. `act`: impose some action that affects the environment

"""

from abc import ABC, abstractmethod

class Controller(ABC):

    def __init__(self)
        return
