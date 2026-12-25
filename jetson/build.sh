#!/bin/bash
# Build a half- and a full-precision TensorRT engine of every network: bash jetson/build.sh models/act
# Run it on the Jetson. An engine only fits the kind of GPU and the TensorRT version it was built with.
set -eu
for model in "$1"/*.onnx; do
    for precision in fp16 fp32; do
        engine="${model%.onnx}.$precision.engine"
        flags=(--onnx="$model" --saveEngine="$engine" --skipInference)
        [ $precision = fp16 ] && flags+=(--fp16)
        /usr/src/tensorrt/bin/trtexec "${flags[@]}" > "${engine%.engine}.log" 2>&1
        echo "$engine"
    done
done
