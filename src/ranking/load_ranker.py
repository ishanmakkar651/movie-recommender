import pickle
import lightgbm as lgb

def load_ranker():
    with open("model/ranker_meta.pkl", "rb") as f:
        meta = pickle.load(f)

    model = lgb.Booster(model_file="model/ranker.txt")
    return model, meta
