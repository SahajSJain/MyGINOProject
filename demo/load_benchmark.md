# Download and load the benchmark inputs

The benchmark used course-prepared files from a private Hugging Face dataset. Obtain access from the dataset owner under the applicable terms. For background and upstream access, see [NeuralOperator CarCFD](https://neuraloperator.github.io/stable/auto_examples/data/plot_mini_car_cfd.html), the [ShapeNet terms](https://huggingface.co/spaces/ShapeNet/README/blob/main/TERMS.md) and [NVIDIA's Ahmed Body release](https://catalog.ngc.nvidia.com/orgs/nvidia/physicsnemo/resources/physicsnemo_ahmed_body_dataset/v1?_lr=1). Upstream downloads use different packaging and require the original preprocessing and split to reproduce this benchmark.

Run these commands from the repository root after access to `SahajJain/gino-data` is granted. PyVista is required to load objects in the archived pickle format. SHA-256 verification alone uses only the Python standard library.

~~~bash
python -m pip install huggingface_hub pyvista
hf auth login
hf download SahajJain/gino-data car.pkl ahmed.pkl --repo-type dataset --local-dir inputs/data
python demo/load_benchmark.py inputs/data/car.pkl --load
python demo/load_benchmark.py inputs/data/ahmed.pkl --load
~~~

Readers who already have the exact files can pass their current paths directly. Without `--load`, the tool just verifies the digest. Use pickles from a trusted source. `--load` verifies the known SHA-256 before deserializing it, then reports the embedded split counts and the shapes of the first test mesh and pressure array. The Ahmed pickle is about 2 GB and loading it requires several gigabytes of RAM. [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli)
