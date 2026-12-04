# PyTorch training on AWS Trainium2

Jupyter notebooks for training models on a trn2.3xlarge with TorchNeuron, the PyTorch backend for AWS Trainium.

| Notebook | What it does | Run time |
|---|---|---|
| [`neuron_tools_tutorial.ipynb`](neuron_tools_tutorial.ipynb) | Neuron command-line tools: `neuron-ls`, `neuron-top` and a cheat sheet for the rest | under 1 min |
| [`resnet/resnet_1core.ipynb`](resnet/resnet_1core.ipynb) | ResNet-18 on CIFAR-10 on one NeuronCore | about 4 min |
| [`resnet/resnet_ddp.ipynb`](resnet/resnet_ddp.ipynb) | The same model on all 4 NeuronCores with DistributedDataParallel, compared with 1 core | about 2 min |
| [`llm/gpt2_ddp.ipynb`](llm/gpt2_ddp.ipynb) | Pre-train a 45M-parameter GPT-2 on TinyStories on 4 NeuronCores, then generate text | about 10 min |

Run times include graph compilation but not the CIFAR-10 download. The notebooks are saved with the output of a full run.

## Results on trn2.3xlarge

| Run | Throughput | Result |
|---|---|---|
| ResNet-18, 1 core, 10 epochs | 2,730 img/s | 90.7% test accuracy |
| ResNet-18, 4 cores, 10 epochs | 7,370 img/s | 89.8% test accuracy |
| GPT-2 (45M), 4 cores, 98M tokens | 219,000 tokens/s | validation loss 1.65 |

## Requirements

- A trn2.3xlarge instance (1 Trainium2 chip, 4 logical NeuronCores, 12 vCPUs).
  The DDP notebooks use every NeuronCore they find, so they also run on larger trn2 instances.
- The AWS Deep Learning AMI for Neuron (Ubuntu 24.04), which provides the venv
  `/opt/aws_neuronx_venv_torch_neuronx_2_14_0` with `torch` 2.14, `torch-neuronx` 2.14 and `neuronx-cc` 2.28.
- `torchvision` (ResNet notebooks) and `transformers` (GPT-2 notebook). The first cell of each notebook installs
  them into the venv if they are missing.

## Running

Start Jupyter from the Neuron venv:

```bash
source /opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/activate
jupyter lab --no-browser --port 8888
```

Open a notebook and select the kernel that uses this venv.

A process keeps its NeuronCores until it exits. Shut down each notebook's kernel before starting the next one,
otherwise the DDP notebooks stop at the "All NeuronCores have to be free" check. `neuron-ls` shows which process holds the cores.

## Files written by the notebooks

These are listed in `.gitignore`:

- `resnet/data/`, `llm/data/`: CIFAR-10 (170 MB) and TinyStories (about 500 MB with the tokenized files)
- `resnet/results/`, `llm/results/`: training logs and model weights
- `resnet/train_ddp.py`, `llm/train_gpt2_ddp.py`: training scripts that the DDP notebooks write and launch with `torchrun`

## Acknowledgments

This work was supported by the [AWS Build on Trainium](https://aws.amazon.com/ai/machine-learning/trainium/research/) program.

## License

The code in this repository is released under the [MIT License](LICENSE).
The datasets the notebooks download keep their own terms: CIFAR-10 is from the University of Toronto,
and TinyStories ([roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)) has its own license on Hugging Face.
