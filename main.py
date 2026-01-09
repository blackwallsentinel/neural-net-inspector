import onnx
from onnx import shape_inference

import onnxruntime as ort
import numpy as np

def get_model_structure(model_path):
    raw_model = onnx.load(model_path)
    model = shape_inference.infer_shapes(raw_model)
    graph = model.graph

    print(f"\n{'='*60}\nMODEL ARCHITECTURE: {model_path}\n{'='*60}")

  
    print("\n[INPUTS]")
    for inp in graph.input:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        dtype = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
        print(f"Name: {inp.name:<20} | Shape: {str(shape):<15} | Type: {dtype}")

    print("\n[LAYERS / NODES]")
    print(f"{'OP TYPE':<15} | {'NAME':<25} | {'INPUTS'}")
    print("-" * 60)
    for node in graph.node:
       # print(f"{node.op_type:<15} | {node.name[:25]:<25} | {node.input}")
       pass

    print("\n[OUTPUTS]")
    for out in graph.output:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
        dtype = onnx.TensorProto.DataType.Name(out.type.tensor_type.elem_type)
        #print(f"Name: {out.name:<20} | Shape: {str(shape):<15} | Type: {dtype}")


   

if __name__ == "__main__":
    get_model_structure("model_int8.onnx")
    get_model_structure("convit_small_Opset18.onnx")
