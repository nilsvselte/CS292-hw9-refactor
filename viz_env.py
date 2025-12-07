# viz_env.py
from dataclasses import dataclass

from bertviz import model_view
from bertviz.neuron_view import show
from bertviz.transformers_neuron_view import (BertModel, BertTokenizer,
                                              GPT2Model, GPT2Tokenizer)
from transformers import AutoModel, AutoTokenizer, utils

utils.logging.set_verbosity_error()


@dataclass
class ModelConfig:
    model_type: str
    model_version: str
    do_lower_case: bool | None = None
