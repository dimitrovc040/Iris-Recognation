from iris.pipeline import IrisPipeline

pipeline = IrisPipeline(camera_index=0)

roi = pipeline.capture_eye_roi()

if roi is not None:
    print("ROI shape:", roi.shape)
else:
    print("Няма заснето око.")