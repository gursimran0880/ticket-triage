"""Export the classifier to ONNX and shrink it for the browser."""

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def export_onnx(model, path: Path):
    """Write the full-precision ONNX file, with free batch size and message length."""
    model = model.cpu().eval()
    # Two rows and seven tokens: a size of 1 would be baked in as a constant.
    ids = torch.randint(0, model.gpt.cfg.vocab_size, (2, 7))
    last = torch.tensor([6, 4])
    batch, steps = torch.export.Dim("batch"), torch.export.Dim("steps", max=model.gpt.cfg.context_length)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (ids, last), str(path), dynamo=True, external_data=False,
        input_names=["ids", "last"], output_names=["logits"],
        dynamic_shapes={"ids": {0: batch, 1: steps}, "last": {0: batch}},
    )


def quantize_token_table(graph, name="gpt.tokens.weight"):
    """Store the word table in 8 bits with one scale per word.

    ONNX Runtime's own Gather quantizer uses a single scale for all 50,257 words, so
    the largest value anywhere sets the precision of every word. This alone fixed
    little (results/browser_spike.json); the block scales in shrink() did most of the work.
    """
    table = next(t for t in graph.initializer if t.name == name)
    weights = numpy_helper.to_array(table)
    scale = np.abs(weights).max(axis=1, keepdims=True) / 127
    small = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
    graph.initializer.remove(table)
    graph.initializer.append(numpy_helper.from_array(small, "token_table_int8"))
    graph.initializer.append(numpy_helper.from_array(scale.astype(np.float32), "token_table_scale"))
    at, gather = next((i, n) for i, n in enumerate(graph.node) if n.op_type == "Gather" and n.input[0] == name)
    ids, out = gather.input[1], gather.output[0]
    graph.node.remove(gather)
    for offset, node in enumerate((
        helper.make_node("Gather", ["token_table_int8", ids], ["token_small"], axis=0),
        helper.make_node("Cast", ["token_small"], ["token_float"], to=TensorProto.FLOAT),
        helper.make_node("Gather", ["token_table_scale", ids], ["token_scale"], axis=0),
        helper.make_node("Mul", ["token_float", "token_scale"], [out]),
    )):
        graph.node.insert(at + offset, node)


def shrink(source: Path, target: Path, bits: int):
    """Store linear weights in blocks of 32 with one scale per block, at 4 or 8 bits."""
    model = onnx.load(str(source))
    quantize_token_table(model.graph)
    quantizer = MatMulNBitsQuantizer(model, bits=bits, block_size=32, is_symmetric=True, accuracy_level=4)
    quantizer.process()
    onnx.save(quantizer.model.model, str(target))


def shrink_standard(source: Path, target: Path, tables=True):
    """ONNX Runtime's usual 8-bit recipe. Kept only to measure why we do not use it."""
    if not tables:
        model = onnx.load(str(source))
        quantize_token_table(model.graph)
        source = target.with_suffix(".tmp.onnx")
        onnx.save(model, str(source))
    quantize_dynamic(
        str(source), str(target), op_types_to_quantize=["MatMul", "Gather"] if tables else ["MatMul"],
        weight_type=QuantType.QInt8, per_channel=True, extra_options={"MatMulConstBOnly": True},
    )
    if not tables:
        source.unlink()


def session(path: Path, threads=4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(sess, ids, last):
    return sess.run(["logits"], {"ids": np.asarray(ids, np.int64), "last": np.asarray(last, np.int64)})[0]
