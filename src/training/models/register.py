from src.training.models.boosting import LGBModel, XGBModel
from src.training.models.linear import LogregModel

REGISTER = {"logreg": LogregModel, "xgb": XGBModel, "lgb": LGBModel}
