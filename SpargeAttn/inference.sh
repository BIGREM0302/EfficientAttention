#python ./inference_examples/wan_infer.py --model wan2_1-1_3b --mode full
#python ./inference_examples/wan_infer.py --model wan2_1-1_3b --mode cdfthreshd --value 0.9
python ./inference_examples/wan_infer.py --model wan2_1-1_3b --mode topk --value 0.2
#python ./inference_examples/ltx_infer.py --mode full
#python ./inference_examples/ltx_infer.py --mode topk --value 0.8
#python ./inference_examples/ltx_infer.py --mode cdfthreshd --value 0.8
#python ./inference_examples/wan_infer.py --model wan2_1-1_3b --mode cdfthreshd --value 0.6