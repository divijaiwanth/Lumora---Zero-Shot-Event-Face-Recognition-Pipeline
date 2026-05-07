import onnxruntime
try:
    session = onnxruntime.InferenceSession('C:/Users/divij/.insightface/models/buffalo_l/det_10g.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
except Exception as e:
    print("ONNX Error:", e)
