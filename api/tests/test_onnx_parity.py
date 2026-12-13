"""The served ONNX graph must match the scikit-learn model it came from."""
import numpy as np
import onnx
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from skl2onnx import to_onnx
from skl2onnx.common.data_types import StringTensorType

from api.app.predictor import Predictor
from ml.data import SYNTHETIC_LABELS, load_synthetic
from ml.onnx_fix import fix_sublinear_tf
from ml.textprep import lowercase
from ml.train import build_pipeline

# Repeated tokens are what broke skl2onnx's sublinear TF (log(1+tf) vs 1+log(tf)).
TRICKY = ["I FEEL SO HAPPY HAPPY HAPPY!!!", "scared scared of the exam, honestly.", "naïve café 123", "sad sad sad sad sad"]


def test_onnx_matches_sklearn(artifacts):
    ds = load_synthetic()
    pipe = build_pipeline().fit([lowercase(t) for t in ds.train.texts], ds.train.labels)
    texts = ds.test.texts + TRICKY
    sk = pipe.predict_proba([lowercase(t) for t in texts])
    preds = Predictor(artifacts).predict(texts)
    served = np.array([[p.probabilities[lbl] for lbl in SYNTHETIC_LABELS] for p in preds])
    assert np.abs(served - sk).max() < 1e-3


def test_sublinear_tf_fix():
    docs = ["day day sad", "suicide rate suicide", "anxiety night anyone anxiety worst", "sad happy day"] * 3
    vec = TfidfVectorizer(lowercase=False, ngram_range=(1, 2), sublinear_tf=True).fit(docs)
    model = to_onnx(vec, initial_types=[("text", StringTensorType([None, 1]))], target_opset={"": 17, "ai.onnx.ml": 3})
    assert fix_sublinear_tf(model) == 1
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"text": np.array(docs[:4], dtype=object).reshape(-1, 1)})[0]
    assert np.abs(got - vec.transform(docs[:4]).toarray()).max() < 1e-6
    onnx.checker.check_model(model)
