import onnx
from onnx import shape_inference
import onnxruntime as ort
import numpy as np
import sys
from InquirerPy import inquirer
from InquirerPy.base.control import Choice

def print_model_inputs(raw_model):
    model = shape_inference.infer_shapes(raw_model)
    graph = model.graph
    print(f"\n{'='*60}\nINPUTS : \n{'='*60}")
    for inp in graph.input:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        dtype = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
        print(f"Name: {inp.name:<20} | Shape: {str(shape):<15} | Type: {dtype}")

def print_layers_nodes(raw_model):
    model = shape_inference.infer_shapes(raw_model)
    graph = model.graph
    print("\n[LAYERS / NODES]")
    print(f"{'OP TYPE':<15} | {'NAME':<25} | {'INPUTS'}")
    print("-" * 60)
    for node in graph.node:
        print(f"{node.op_type:<15} | {node.name[:25]:<25} | {node.input}")

def print_outputs(raw_model):
    model = shape_inference.infer_shapes(raw_model)
    graph = model.graph
    print("\n[OUTPUTS]")
    for out in graph.output:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
        dtype = onnx.TensorProto.DataType.Name(out.type.tensor_type.elem_type)
        print(f"Name: {out.name:<20} | Shape: {str(shape):<15} | Type: {dtype}")

def print_weights_and_scales(raw_model):
    weights = {node.name: onnx.numpy_helper.to_array(node) for node in raw_model.graph.initializer}
    print("\n[WEIGHTS, SCALES]")
    for name, value in weights.items():
        if "scale" in name.lower() or "zero_point" in name.lower():
            print(f"Name: {name}, Value: {value}")

def run_cli():
    try:
        model_path = "model_uint8.onnx"
        model = onnx.load(model_path)
    except FileNotFoundError:
        print(f"Error: {model_path} not found.")
        return

    actions = {
        "INPUTS": print_model_inputs,
        "LAYERS / NODES": print_layers_nodes,
        "OUTPUTS": print_outputs,
        "WEIGHTS, SCALES": print_weights_and_scales,
    }

    options = [
        "INPUTS",
        "LAYERS / NODES",
        "OUTPUTS",
        "WEIGHTS, SCALES",
        Choice(value=None, name="Exit"),
    ]

    while True:
        selection = inquirer.select(
            message="Select which part of the model you want more information on:",
            choices=options,
            default=options[0],
        ).execute()

        if selection is None:
            print("Exiting...")
            break

        action_function = actions.get(selection)
        if action_function:
            action_function(model)
            print("\n" + "-"*60 + "\n")

if __name__ == "__main__":
    run_cli()