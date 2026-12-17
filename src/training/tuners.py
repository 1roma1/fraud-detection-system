from src.training.interfaces import ModelFactory


class NoTuner:
    def __init__(self, params: dict):
        self.params = params

    def tune(self, factory: ModelFactory, folds: list) -> dict:
        return dict(self.params)
