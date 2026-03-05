from iris.pipeline_tasks import IrisPipelineTasks

p = IrisPipelineTasks(camera_index=1, model_path="face_landmarker.task")
roi = p.capture_eye_roi()
print("ROI:", None if roi is None else roi.shape)