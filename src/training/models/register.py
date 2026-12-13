from src.training.models.linear import LogregModel
from src.training.models.boosting import XGBModel, LGBModel

REGISTER = {
    "logreg": LogregModel,
    "xgb": XGBModel,
    "lgb": LGBModel
}
