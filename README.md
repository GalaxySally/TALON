<div align="center">

# TALON: A Temporally Aware Longitudinal Framework for Radiology Report Generation

</div>

## 🚩 Getting Started

### Environment

```bash
conda create -n talon python=3.10
conda activate talon
pip install -r requirements.txt
```

The released code was tested with PyTorch 2.3.1, CUDA 11.8,
Transformers 4.44.2, and PyTorch Lightning 2.6.5.

### Dataset

We use [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/).
After obtaining PhysioNet access, place the medical images under:

```text
Datasets/files/mimic-cxr/images
```

Place the processed longitudinal annotation at
`DataJSON/talon_mimic_cxr.json`. See [`DataJSON/example_annotations.json`](DataJSON/example_annotations.json)
for the expected longitudinal annotation format.

The view-position mapping is provided as `DataJSON/talon_view_embedding.json`.

### Model and Evaluation Checkpoints

| Model | Role | Source |
| --- | --- | --- |
| RAD-DINO | Image encoder | [Hugging Face](https://huggingface.co/microsoft/rad-dino) |
| CXR-BERT | Clinical text encoder | [Hugging Face](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized) |
| DistilGPT2 | Report decoder | [Hugging Face](https://huggingface.co/distilbert/distilgpt2) |
| cvt2distilgpt2 | Clinical decoder initialization | [GitHub](https://github.com/aehrc/cvt2distilgpt2) |
| CheXbert | Clinical efficacy evaluator | [Hugging Face](https://huggingface.co/MK-runner/RRG-metrics-pretrained-model) |
| BERT base uncased | CheXbert backbone | [Hugging Face](https://huggingface.co/google-bert/bert-base-uncased) |
| RadGraph | Clinical relation evaluator | [PhysioNet](https://physionet.org/content/radgraph/1.0.0/) |

## 🧩 Model Checkpoints

| Dataset | Checkpoints | Generated Reports |
| --- | --- | --- |
| **MIMIC-CXR** | [HuggingFace](https://huggingface.co/galaxysally/TALON/tree/main/checkpoints/mimic-cxr) | [CSV](https://github.com/GalaxySally/TALON/blob/main/generated_reports/TALON_CXR_GR.csv) |
| **MIMIC-ABN** | [HuggingFace](https://huggingface.co/galaxysally/TALON/tree/main/checkpoints/mimic-abn) | [CSV](https://github.com/GalaxySally/TALON/blob/main/generated_reports/TALON_ABN_GR.csv) |

> Generated reports contain `dicom_id` and TALON outputs only; reference reports can be recovered from MIMIC-CXR with PhysioNet access.
> Because beam-search decoding is not fully deterministic, re-running the test may differ from the paper by about ±0.002.

## 🧠 Training

Stage 1 pretraining:

```bash
bash script/MIMIC-CXR/talon_pretrain.sh
```

Stage 2 finetuning:

```bash
bash script/MIMIC-CXR/talon_finetune.sh
```

## 📝 Testing

```bash
bash script/MIMIC-CXR/talon_test.sh
```

## ❤️ Acknowledgements

- [MLRG](https://github.com/mk-runner/MLRG): Some code and the MIMIC-CXR data
  organization are based on MLRG.
- [cvt2distilgpt2](https://github.com/aehrc/cvt2distilgpt2): Text-generation
  decoder initialization framework.
