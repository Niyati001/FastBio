from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SupportedModel:
    id: str
    area: str
    kernels: Tuple[str, ...]
    source: str
    loader: Callable[..., nn.Module]


def _timm(name: str, **kw):
    def load(**over):
        import timm
        return timm.create_model(name, pretrained=over.pop("pretrained", True), **{**kw, **over})
    return load


def _hf(name: str, cls: str = "AutoModel"):
    def load(**over):
        import transformers
        return getattr(transformers, cls).from_pretrained(name, **over)
    return load


def _openfold(preset: str):
    def load(**over):
        from openfold.config import model_config
        from openfold.model.model import AlphaFold
        return AlphaFold(model_config(preset, **over))
    return load


def _local(path: str):
    def load(**over):
        return torch.load(path, map_location=over.get("map_location", "cpu"), weights_only=False)
    return load


CATALOG: Dict[str, SupportedModel] = {
    m.id: m
    for m in [
        SupportedModel("MahmoodLab/UNI", "pathology", ("tumor_region",), "hf-hub",
                       _timm("hf-hub:MahmoodLab/uni", init_values=1e-5, dynamic_img_size=True)),
        SupportedModel("prov-gigapath/prov-gigapath", "pathology", ("tumor_region",), "hf-hub",
                       _timm("hf_hub:prov-gigapath/prov-gigapath")),
        SupportedModel("paige-ai/Virchow2", "pathology", ("tumor_region",), "hf-hub",
                       _timm("hf-hub:paige-ai/Virchow2", mlp_layer=None)),
        SupportedModel("mahmoodlab/CLAM", "pathology", ("mil_pooling", "stain_normalization"), "github",
                       _local("checkpoints/clam_sb.pt")),
        SupportedModel("fastbio/icu-deterioration", "clinical", ("vitals_deterioration",), "fastbio",
                       _local("checkpoints/icu_deterioration.pt")),
        SupportedModel("fastbio/grud-mimic", "clinical", ("vitals_imputation",), "fastbio",
                       _local("checkpoints/grud_mimic.pt")),
        SupportedModel("fastbio/genome-assembler", "genomics",
                       ("assembly_graph", "read_alignment", "resistance_scan"), "fastbio",
                       _local("checkpoints/assembler.pt")),
        SupportedModel("facebook/esm2_t33_650M_UR50D", "protein", ("plm_attention",), "hf",
                       _hf("facebook/esm2_t33_650M_UR50D", "EsmModel")),
        SupportedModel("facebook/esm2_t36_3B_UR50D", "protein", ("plm_attention",), "hf",
                       _hf("facebook/esm2_t36_3B_UR50D", "EsmModel")),
        SupportedModel("facebook/esmfold_v1", "protein", ("plm_attention", "triangle_update"), "hf",
                       _hf("facebook/esmfold_v1", "EsmForProteinFolding")),
        SupportedModel("openfold/model_1_ptm", "protein", ("triangle_update",), "openfold",
                       _openfold("model_1_ptm")),
    ]
}


def supported(area: str = None) -> List[SupportedModel]:
    return [m for m in CATALOG.values() if area is None or m.area == area]


def load(model_id: str, accelerate: bool = True, **kw) -> nn.Module:
    if model_id not in CATALOG:
        raise KeyError(f"{model_id} is not in the FastBio catalog. Run `fastbio models` to list supported models.")
    model = CATALOG[model_id].loader(**kw)
    if accelerate:
        from fastbio.accelerate import accelerate as _acc
        return _acc(model, only=CATALOG[model_id].kernels + ("fused_attention", "fused_linear_gelu"))
    return model
