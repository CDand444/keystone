"""OpenCV Zoo tensor formats, coordinate mapping, and offline model provisioning."""

import hashlib
import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from keystone.config import FacesConfig
from keystone.face import (
    DETECTOR_MODELS,
    FACE_EMBED_DIM,
    RECOGNIZER_MODELS,
    FaceAnalyzer,
    FaceModelSpec,
    SFaceEmbedder,
    YuNetDetector,
    ensure_face_model,
)


def test_yunet_decodes_bgr_grid_centers_and_keypoints_in_image_coordinates():
    size = 64
    outputs = {}
    for stride in (8, 16, 32):
        cells = (size // stride) ** 2
        for head, width in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)):
            outputs[f"{head}_{stride}"] = np.zeros((1, cells, width), dtype=np.float32)
    # Both levels predict the same box. Keep the higher-scoring prediction during NMS.
    outputs["cls_8"][0, 11] = .81
    outputs["obj_8"][0, 11] = 1
    outputs["bbox_8"][0, 11] = [0, .5, np.log(2), np.log(2)]
    outputs["kps_8"][0, 11] = [-.5, .25, .5, .25, 0, .5, -.35, .75, .35, .75]
    outputs["cls_16"][0, 1] = .64
    outputs["obj_16"][0, 1] = 1
    outputs["bbox_16"][0, 1] = [.5, .75, 0, 0]

    def run(names, inputs):
        pixels = inputs["input"]
        assert pixels.shape == (1, 3, size, size)
        np.testing.assert_array_equal(pixels[0, :, 0, 0], [33, 22, 11])
        assert not pixels[0, :, 32:].any()
        return [outputs[name] for name in names]

    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input", shape=[1, 3, size, size])]
    session.get_outputs.return_value = [SimpleNamespace(name=name) for name in reversed(outputs)]
    session.run.side_effect = run
    detector = YuNetDetector(session, input_size=size)
    frame = Image.new("RGB", (32, 16), (11, 22, 33))
    (box, score, landmarks), = detector.detect(frame, score_threshold=.7)
    assert score == pytest.approx(.9)
    np.testing.assert_allclose(box, [8, 2, 16, 10])
    np.testing.assert_allclose(landmarks, [[10, 5], [14, 5], [12, 6], [10.6, 7], [13.4, 7]])
    assert detector.detect(frame, score_threshold=.95) == []
    with pytest.raises(ValueError, match="det_size"):
        YuNetDetector(session, input_size=320)


def test_sface_preserves_cosine_in_protect_vectors():
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="rgb", shape=[1, 3, 112, 112])]
    session.get_outputs.return_value = [SimpleNamespace(name="features", shape=[1, 128])]
    vectors = np.zeros((2, 128), np.float32)
    vectors[0, :2], vectors[1, :2] = [3, 4], [0, 2]
    session.run.side_effect = [[row[None]] for row in vectors]
    embedder = SFaceEmbedder(session)
    image = Image.new("RGB", (112, 112), (100, 20, 3))
    output = embedder.embed([image, image])
    assert output.shape == (2, FACE_EMBED_DIM) and output.dtype == np.float32
    assert not output[:, 128:].any()
    np.testing.assert_allclose(np.linalg.norm(output, axis=1), 1)
    assert output[0] @ output[1] == pytest.approx(.8)
    names, inputs = session.run.call_args.args
    assert names == ["features"]
    np.testing.assert_array_equal(inputs["rgb"][0, :, 0, 0], [100, 20, 3])
    assert embedder.embed([]).shape == (0, FACE_EMBED_DIM)
    session.run.side_effect = [[np.zeros((1, 128), np.float32)]]
    with pytest.raises(ValueError, match="norm"):
        embedder.embed([image])


def test_zoo_models_are_pinned_and_work_offline(tmp_path, monkeypatch):
    payload = b"test model"
    spec = FaceModelSpec(None, "example/model.onnx", hashlib.sha256(payload).hexdigest())
    request = Mock(side_effect=lambda *_args, **_kwargs: io.BytesIO(payload))
    monkeypatch.setattr("urllib.request.urlopen", request)
    with pytest.raises(FileNotFoundError):
        ensure_face_model(spec, tmp_path, auto_download=False)
    request.assert_not_called()
    file = ensure_face_model(spec, tmp_path, auto_download=True)
    assert file.read_bytes() == payload and request.call_args.args[0].full_url == spec.url
    assert ensure_face_model(spec, tmp_path, auto_download=False) == file
    file.write_bytes(b"prior bytes")
    request.side_effect = lambda *_args, **_kwargs: io.BytesIO(b"wrong download")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_face_model(spec, tmp_path, auto_download=True)
    assert file.read_bytes() == b"prior bytes" and list(tmp_path.iterdir()) == [file]
    cfg = FacesConfig(detector="yunet", recognizer="sface", model_dir=str(tmp_path))
    assert FaceAnalyzer(cfg).model_id == (
        f"yunet:{DETECTOR_MODELS['yunet'].sha256[:12]}+sface:{RECOGNIZER_MODELS['sface'].sha256[:12]}"
    )
    assert FaceAnalyzer(FacesConfig()).model_id != FaceAnalyzer(cfg).model_id
