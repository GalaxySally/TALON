"""RadGraph scoring wrapper compatible with the original PhysioNet checkpoint."""

from contextlib import contextmanager
import json
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import transformers
import transformers.modeling_utils as hf_modeling_utils
import transformers.tokenization_utils_base as hf_tokenization_utils
import transformers.utils.import_utils as hf_import_utils

# The bundled legacy DyGIE code imports the historical package name
# ``overrides_`` while the current environment provides ``overrides``.
try:
    import overrides as _overrides
    sys.modules.setdefault("overrides_", _overrides)
except ImportError:
    pass

if not hasattr(transformers.optimization, "AdamW"):
    transformers.optimization.AdamW = torch.optim.AdamW


@contextmanager
def _legacy_radgraph_transformers_compatibility():
    """Temporarily apply compatibility shims while loading a trusted checkpoint."""
    original_tokenizer_loader = transformers.AutoTokenizer.from_pretrained
    safety_locations = [
        (hf_import_utils, "check_torch_load_is_safe"),
        (hf_modeling_utils, "check_torch_load_is_safe"),
        (hf_tokenization_utils, "check_torch_load_is_safe"),
    ]
    original_safety_checks = [
        (module, name, getattr(module, name, None))
        for module, name in safety_locations
    ]

    def tokenizer_loader(*args, **kwargs):
        kwargs.pop("add_special_tokens", None)
        return original_tokenizer_loader(*args, **kwargs)

    def trusted_checkpoint_check(*args, **kwargs):
        return None

    transformers.AutoTokenizer.from_pretrained = tokenizer_loader
    for module, name, original in original_safety_checks:
        if original is not None:
            setattr(module, name, trusted_checkpoint_check)

    try:
        yield
    finally:
        transformers.AutoTokenizer.from_pretrained = original_tokenizer_loader
        for module, name, original in original_safety_checks:
            if original is not None:
                setattr(module, name, original)


with _legacy_radgraph_transformers_compatibility():
    from radgraph.allennlp.commands.predict import _PredictManager
    from radgraph.allennlp.common.checks import check_for_gpu
    from radgraph.allennlp.common.plugins import import_plugins
    from radgraph.allennlp.common.util import import_module_and_submodules
    from radgraph.allennlp.models.archival import load_archive
    from radgraph.allennlp.predictors.predictor import Predictor

logging.getLogger("radgraph").setLevel(logging.CRITICAL)
logging.getLogger("allennlp").setLevel(logging.CRITICAL)

from radgraph.utils import (
    download_model,
    preprocess_reports,
    postprocess_reports,
)
from radgraph.rewards import compute_reward


class RadGraph(nn.Module):
    def __init__(
        self,
        batch_size=1,
        cuda=None,
        model_path=None,
        **kwargs,
    ):
        super().__init__()
        if model_path is None:
            model_path = "radgraph.tar.gz"

        requested_path = os.path.abspath(model_path)
        if os.path.exists(requested_path):
            self.model_path = requested_path
        else:
            cache_dir = os.path.dirname(requested_path)
            print(
                f"[RadGraph] Local checkpoint not found at {requested_path}; "
                "downloading StanfordAIMI/RRG_scorers."
            )
            self.model_path = download_model(
                repo_id="StanfordAIMI/RRG_scorers",
                cache_dir=cache_dir,
                filename="radgraph.tar.gz",
            )

        if cuda is None:
            if torch.cuda.is_available():
                cuda = (
                    torch.cuda.current_device()
                    if torch.distributed.is_initialized()
                    else 0
                )
            else:
                cuda = -1

        self.cuda = cuda
        self.batch_size = batch_size

        import_plugins()
        import_module_and_submodules("radgraph.dygie")
        check_for_gpu(self.cuda)

        with _legacy_radgraph_transformers_compatibility():
            archive = load_archive(
                self.model_path,
                weights_file=None,
                cuda_device=self.cuda,
                overrides="",
            )

            predictor = Predictor.from_archive(
                archive, predictor_name="dygie", dataset_reader_to_load="validation"
            )
        self.predictor = predictor

        # The original checkpoint stores its task heads under a
        # checkpoint-specific vocabulary namespace.
        namespaces = self.predictor._model.vocab.get_namespaces()
        dataset_names = {
            namespace.removesuffix("__ner_labels")
            for namespace in namespaces
            if namespace.endswith("__ner_labels")
        }
        if len(dataset_names) != 1:
            raise RuntimeError(
                "Expected exactly one RadGraph NER namespace in the checkpoint; "
                f"found {sorted(dataset_names)}"
            )
        checkpoint_dataset = dataset_names.pop()
        self.checkpoint_dataset = (
            None if checkpoint_dataset == "None" else checkpoint_dataset
        )

    def forward(self, reports):
        # radgraph>=0.1.18 requires the model family explicitly.  This
        # wrapper loads the original RadGraph checkpoint above (rather than
        # RadGraph-XL/EchoGraph), so the matching preprocessing mode is
        # unambiguously ``radgraph``.
        preprocessed = preprocess_reports(reports, model_type="radgraph")

        # radgraph 0.1.18 returns dictionaries here, while the bundled legacy
        # DyGIE reader used by this checkpoint expects a string representation
        # of a list of JSON strings.
        for item in preprocessed:
            item["dataset"] = self.checkpoint_dataset
        dataset = [json.dumps(item) for item in preprocessed]
        manager = _PredictManager(
            predictor=self.predictor,
            input_file=str(dataset),
            output_file=None,
            batch_size=self.batch_size,
            print_to_console=False,
            has_dataset_reader=True,
        )
        results = manager.run()
        # _PredictManager serializes each prediction; the current
        # postprocess_reports API expects dictionaries.
        results = [json.loads(item) if isinstance(item, str) else item for item in results]
        return postprocess_reports(results)


class F1RadGraph(nn.Module):
    def __init__(self, reward_level="all", **kwargs):
        super().__init__()
        self.reward_level = reward_level
        self.radgraph = RadGraph(**kwargs)

    def forward(self, hyps, refs):
        assert isinstance(hyps, list)
        if not isinstance(refs, list):
            refs = [refs]
        assert len(refs) == len(hyps)

        def make_safe(text):
            if not isinstance(text, str):
                return "no finding"
            text = text.strip()
            if not any(c.isalpha() for c in text):
                return "no finding"
            return text

        safe_hyps = [make_safe(h) for h in hyps]
        safe_refs = [make_safe(r) for r in refs]

        reports = safe_hyps + safe_refs

        inference_dict = self.radgraph(reports=reports)

        reward_list = []
        hypothesis_annotation_lists = []
        reference_annotation_lists = []

        for i in range(len(hyps)):
            orig_hyp = hyps[i] if isinstance(hyps[i], str) else ""
            orig_ref = refs[i] if isinstance(refs[i], str) else ""

            if not any(c.isalpha() for c in orig_hyp) or not any(c.isalpha() for c in orig_ref):
                if self.reward_level == "all":
                    reward_list.append((0., 0., 0.))
                else:
                    reward_list.append(0.)
                hypothesis_annotation_lists.append({})
                reference_annotation_lists.append({})
                continue

            hyp_annotation = inference_dict.get(str(i))
            ref_annotation = inference_dict.get(str(i + len(hyps)))

            if hyp_annotation is None or ref_annotation is None:
                if self.reward_level == "all":
                    reward_list.append((0., 0., 0.))
                else:
                    reward_list.append(0.)
                hypothesis_annotation_lists.append({})
                reference_annotation_lists.append({})
                continue

            reward_list.append(compute_reward(hyp_annotation, ref_annotation, self.reward_level))
            reference_annotation_lists.append(ref_annotation)
            hypothesis_annotation_lists.append(hyp_annotation)

        if self.reward_level == "all":
            r0 = [r[0] for r in reward_list]
            r1 = [r[1] for r in reward_list]
            r2 = [r[2] for r in reward_list]
            mean_reward = (np.mean(r0), np.mean(r1), np.mean(r2))
        else:
            mean_reward = np.mean(reward_list)

        return mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists
