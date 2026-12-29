"""Load fitted scalers from package and legacy script artifacts."""
import pickle


def load_scaler(path):
    if __package__:
        from .scaling import ZScoreScaler
    else:
        from scaling import ZScoreScaler

    class ScalerUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module in {"feature_engineering", "DeepCard.feature_engineering", "scaling", "DeepCard.scaling"} and name == "ZScoreScaler":
                return ZScoreScaler
            return super().find_class(module, name)

    with open(path, "rb") as handle:
        return ScalerUnpickler(handle).load()


