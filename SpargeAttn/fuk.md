pip install flash-attn --no-build-isolation --no-cache-dir

export EXT_PARALLEL=4
export MAX_JOBS=32
export NVCC_APPEND_FLAGS="--threads 8"

python setup.py install
pip install . --no-build-isolation

Use this:
python setup.py build_ext --inplace

python -c "import sageattention; print('sageattention OK')"

python - << 'EOF'
import sageattention
print("sageattention imported")
print(sageattention.__version__)
EOF