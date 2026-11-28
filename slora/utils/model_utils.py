from transformers.configuration_utils import PretrainedConfig

from slora.mprophet.model_config import get_config_json


def get_model_config(model_dir, dummy=False):
    if dummy:
        try:
            model_cfg = get_config_json(model_dir)
        except NotImplementedError as e:
            model_cfg, _ = PretrainedConfig.get_config_dict(model_dir)
    else:
        model_cfg, _ = PretrainedConfig.get_config_dict(model_dir)
    return model_cfg


def resolve_request_limits(model_config, token_pool, input_limit=None, total_limit=None):
    context_length = model_config.get('max_sequence_length') or model_config.get('max_position_embeddings')
    if total_limit is None:
        total_limit = min(context_length or 3072, token_pool - 1)
    if input_limit is None:
        input_limit = total_limit - 1 if context_length else min(2048, total_limit - 1)
    if not 0 < input_limit < total_limit:
        raise ValueError('Request limits must satisfy 0 < max_req_input_len < max_req_total_len')
    return input_limit, total_limit

