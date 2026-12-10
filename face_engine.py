import numpy as np
from deepface import DeepFace

class FaceEngine:
    """Extracts a face embedding; first launch may download model weights."""
    def embed(self,image_path):
        reps=DeepFace.represent(img_path=image_path,model_name="Facenet512",detector_backend="opencv",enforce_detection=True,align=True)
        if len(reps)!=1:return None
        v=np.asarray(reps[0]["embedding"],dtype=np.float32); n=np.linalg.norm(v)
        return None if n==0 else v/n
