from typing import Tuple
from transformers import AutoModel, AutoTokenizer
from bertviz.transformers_neuron_view import GPT2Model, GPT2Tokenizer, BertModel, BertTokenizer

def load_gpt2(model_version: str = "gpt2") -> Tuple[GPT2Model, GPT2Tokenizer, str]:
    """
    Load a GPT-2 model and tokenizer for neuron visualization.

    Returns
    -------
    model : GPT2Model
    tokenizer : GPT2Tokenizer
    model_type : str
        String identifier expected by bertviz.neuron_view.show.
    """
    model = GPT2Model.from_pretrained(model_version)
    tokenizer = GPT2Tokenizer.from_pretrained(model_version)
    return model, tokenizer, "gpt2"

def load_bert_for_neuron_view(
    model_version: str = "bert-base-uncased",
    do_lower_case: bool = True,
):
    """
    Load a BERT model and tokenizer for neuron visualization.
    """
    model = BertModel.from_pretrained(model_version)
    tokenizer = BertTokenizer.from_pretrained(model_version, do_lower_case=do_lower_case)
    return model, tokenizer, "bert"

def load_bert_for_attention_view(model_version: str = "bert-base-uncased"):
    """
    Load a BERT model with attentions enabled for model_view visualizations.
    """
    model = AutoModel.from_pretrained(model_version, output_attentions=True)
    tokenizer = AutoTokenizer.from_pretrained(model_version)
    return model, tokenizer
