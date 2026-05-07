import traceback
from insightface.model_zoo import model_zoo

try:
    model_zoo.get_model('C:/Users/divij/.insightface/models/buffalo_l/det_10g.onnx')
except Exception as e:
    import sys
    print("Caught Exception:", sys.exc_info()[1])
