import os
from src.partie2.preprocess import build_feature_matrix_from_paths
from src.partie2.model_sklearn import build_image_pipeline, train_image_model


def test_feature_extraction_and_train_one():
    # find any image in jsrt_subset
    base = os.path.join(os.getcwd(), 'jsrt_subset')
    img_path = None
    for root, dirs, files in os.walk(base):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(root, f)
                break
        if img_path:
            break
    assert img_path is not None, 'Aucune image trouvée dans jsrt_subset'

    X = build_feature_matrix_from_paths([img_path], size=(128,128))
    assert X.shape[0] == 1

    # train tiny pipeline
    pipeline = build_image_pipeline(quick=True)
    y = [0]
    model = train_image_model(pipeline, X, y)
    preds = model.predict(X)
    assert len(preds) == 1
