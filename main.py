import pickle
from pathlib import Path

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

from nani_predict import X_COLS


BASE = Path(__file__).parent

# モデルとエンコーダーをロード
with open(BASE / "nani_model.pickle", "rb") as f:
    model = pickle.load(f)

with open(BASE / "nani_enc.pickle", "rb") as f:
    enc = pickle.load(f)

# 1) OneHotEncoder を ONNX に変換
initial_type_enc = [("input", StringTensorType([None, len(X_COLS)]))]
onnx_enc = convert_sklearn(
    enc,
    initial_types=initial_type_enc,
    target_opset=12,
)

with open(BASE / "nani_enc.onnx", "wb") as f:
    f.write(onnx_enc.SerializeToString())

# 2) OneHotEncoder の出力次元を取得
if hasattr(enc, "get_feature_names"):
    n_features = len(enc.get_feature_names())
else:
    n_features = sum(len(categories) for categories in enc.categories_)

# 3) RandomForestClassifier を ONNX に変換
#    ZipMap を外し、クラスラベルを第3出力として保持する
initial_type_model = [("input", FloatTensorType([None, n_features]))]
onnx_model = convert_sklearn(
    model,
    initial_types=initial_type_model,
    target_opset=12,
    options={
        id(model): {
            "zipmap": False,
            "output_class_labels": True,
        }
    },
)

with open(BASE / "nani_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())