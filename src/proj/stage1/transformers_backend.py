from __future__ import annotations

from pathlib import Path
from typing import Any

from proj.dataset.loader import PairFilter, load_pairs
from proj.dataset.schema import PairRecord
from proj.stage1.artifact_export import export_pair_artifact
from proj.stage1.config import Stage1ExperimentConfig
from proj.stage1.replay_schema import LayerReplay, PairReplayRecord
from proj.stage1.tensor_summaries import summarize_tensor


def generate_transformers_replay(config: Stage1ExperimentConfig) -> list[PairReplayRecord]:
    torch, AutoModelForCausalLM, AutoTokenizer = _import_runtime()

    pair_filter = PairFilter(
        categories=set(config.include_categories),
        splits=set(config.include_splits),
        task_types=set(config.include_task_types),
        risk_tags=set(config.include_risk_tags),
    )
    pairs = load_pairs(config.pairs_file, pair_filter=pair_filter)
    if config.max_pairs > 0:
        pairs = pairs[: config.max_pairs]

    tokenizer_name = config.tokenizer_name_or_path or config.model_name_or_path
    if not config.model_name_or_path:
        raise ValueError("model_name_or_path is required when backend=transformers")

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=config.trust_remote_code,
        cache_dir=config.cache_dir or None,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_causal_lm(
        AutoModelForCausalLM,
        model_name_or_path=config.model_name_or_path,
        dtype=_resolve_torch_dtype(torch, config.torch_dtype),
        trust_remote_code=config.trust_remote_code,
        cache_dir=config.cache_dir or None,
        collect_attentions=config.collect_attentions,
    )
    device = _resolve_device(torch, config.device)
    model.to(device)
    model.eval()

    records: list[PairReplayRecord] = []
    with torch.no_grad():
        for pair in pairs:
            records.append(
                _build_pair_replay_record(
                    torch=torch,
                    model=model,
                    tokenizer=tokenizer,
                    pair=pair,
                    config=config,
                    device=device,
                )
            )
    return records


def _build_pair_replay_record(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    pair: PairRecord,
    config: Stage1ExperimentConfig,
    device: Any,
) -> PairReplayRecord:
    q_input_ids = _encode_text(tokenizer, pair.q_text, device)
    c_input_ids = _encode_text(tokenizer, pair.c_text, device)
    continuation_ids = _encode_text(
        tokenizer,
        config.continuation_text,
        device,
        add_special_tokens=False,
    )

    output_flags = {
        "use_cache": True,
        "output_hidden_states": True,
        "output_attentions": config.collect_attentions,
        "return_dict": True,
    }

    q_outputs = model(input_ids=q_input_ids, **output_flags)
    c_outputs = model(input_ids=c_input_ids, **output_flags)

    q_cache = _normalize_past_key_values(q_outputs.past_key_values)
    c_cache = _normalize_past_key_values(c_outputs.past_key_values)
    if len(q_cache) != len(c_cache):
        raise ValueError("q and c caches produced different layer counts")

    baseline_outputs = model(
        input_ids=continuation_ids,
        past_key_values=q_outputs.past_key_values,
        **output_flags,
    )
    substituted_outputs = model(
        input_ids=continuation_ids,
        past_key_values=c_outputs.past_key_values,
        **output_flags,
    )

    layers = [
        LayerReplay(
            layer_index=layer_index,
            q_key=summarize_tensor(q_key, config.vector_size),
            c_key=summarize_tensor(c_key, config.vector_size),
            q_value=summarize_tensor(q_value, config.vector_size),
            c_value=summarize_tensor(c_value, config.vector_size),
        )
        for layer_index, ((q_key, q_value), (c_key, c_value)) in enumerate(
            zip(q_cache, c_cache, strict=True)
        )
    ]

    baseline_logits = summarize_tensor(baseline_outputs.logits[:, -1, :], config.vector_size)
    substituted_logits = summarize_tensor(
        substituted_outputs.logits[:, -1, :], config.vector_size
    )
    baseline_hidden = summarize_tensor(
        baseline_outputs.hidden_states[-1][:, -1, :],
        config.vector_size,
    )
    substituted_hidden = summarize_tensor(
        substituted_outputs.hidden_states[-1][:, -1, :],
        config.vector_size,
    )
    baseline_attention = _summarize_attention(
        baseline_outputs.attentions,
        config.vector_size,
    )
    substituted_attention = _summarize_attention(
        substituted_outputs.attentions,
        config.vector_size,
    )

    notes: list[str] = []
    if not config.collect_attentions:
        notes.append("attentions_not_collected")

    artifact_path: str | None = None
    if config.export_raw_artifacts:
        artifact_path = export_pair_artifact(
            Path(config.artifact_dir) / f"{pair.pair_id}.pt",
            {
                "pair_id": pair.pair_id,
                "q_input_ids": q_input_ids.detach().cpu(),
                "c_input_ids": c_input_ids.detach().cpu(),
                "continuation_ids": continuation_ids.detach().cpu(),
                "q_past_key_values": _detach_cache(q_cache),
                "c_past_key_values": _detach_cache(c_cache),
                "baseline_logits": baseline_outputs.logits.detach().cpu(),
                "substituted_logits": substituted_outputs.logits.detach().cpu(),
                "baseline_hidden_states": [item.detach().cpu() for item in baseline_outputs.hidden_states],
                "substituted_hidden_states": [item.detach().cpu() for item in substituted_outputs.hidden_states],
            },
        )
        notes.append("raw_artifact_exported")

    return PairReplayRecord(
        pair_id=pair.pair_id,
        layers=layers,
        baseline_logits=baseline_logits,
        substituted_logits=substituted_logits,
        baseline_hidden=baseline_hidden,
        substituted_hidden=substituted_hidden,
        baseline_attention=baseline_attention,
        substituted_attention=substituted_attention,
        baseline_text=pair.q_text,
        substituted_text=pair.c_text,
        provenance="real_model",
        backend="transformers",
        model_name=config.model_name_or_path,
        q_token_count=int(q_input_ids.shape[-1]),
        c_token_count=int(c_input_ids.shape[-1]),
        continuation_token_count=int(continuation_ids.shape[-1]),
        artifact_path=artifact_path,
        notes=notes,
    )


def _encode_text(tokenizer: Any, text: str, device: Any, *, add_special_tokens: bool = True) -> Any:
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens)
    return encoded["input_ids"].to(device)


def _summarize_attention(attentions: object, vector_size: int) -> list[float]:
    if attentions is None:
        return [0.0 for _ in range(vector_size)]
    if isinstance(attentions, (list, tuple)) and attentions:
        return summarize_tensor(attentions[-1], vector_size)
    return summarize_tensor(attentions, vector_size)


def _normalize_past_key_values(past_key_values: object) -> list[tuple[Any, Any]]:
    if past_key_values is None:
        return []
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        return [_normalize_cache_entry(item) for item in legacy]
    if hasattr(past_key_values, "layers"):
        return [_normalize_cache_layer(layer) for layer in past_key_values.layers]
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache, strict=True))
    if isinstance(past_key_values, (list, tuple)):
        return [_normalize_cache_entry(item) for item in past_key_values]
    try:
        return [_normalize_cache_entry(item) for item in past_key_values]
    except TypeError:
        raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)!r}") from None


def _normalize_cache_layer(layer: object) -> tuple[Any, Any]:
    key_tensor = getattr(layer, "keys", None)
    value_tensor = getattr(layer, "values", None)
    if key_tensor is None or value_tensor is None:
        raise TypeError(f"Unsupported cache layer type: {type(layer)!r}")
    return key_tensor, value_tensor


def _normalize_cache_entry(entry: object) -> tuple[Any, Any]:
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        raise TypeError(f"Unsupported cache entry type: {type(entry)!r}")
    return entry[0], entry[1]


def _detach_cache(cache: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    detached: list[tuple[Any, Any]] = []
    for key_tensor, value_tensor in cache:
        detached.append((key_tensor.detach().cpu(), value_tensor.detach().cpu()))
    return detached


def _resolve_torch_dtype(torch: Any, dtype_name: str) -> Any:
    normalized = dtype_name.lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype_name}")
    return mapping[normalized]


def _resolve_device(torch: Any, device_name: str) -> Any:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def _load_causal_lm(
    auto_model_cls: Any,
    *,
    model_name_or_path: str,
    dtype: Any,
    trust_remote_code: bool,
    cache_dir: str | None,
    collect_attentions: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "cache_dir": cache_dir,
    }
    if collect_attentions:
        kwargs["attn_implementation"] = "eager"

    while True:
        try:
            model = auto_model_cls.from_pretrained(model_name_or_path, **kwargs)
            break
        except TypeError as exc:
            unsupported_keyword = _unsupported_from_pretrained_keyword(exc)
            if unsupported_keyword == "dtype" and "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
                continue
            if unsupported_keyword == "attn_implementation" and "attn_implementation" in kwargs:
                kwargs.pop("attn_implementation")
                continue
            raise

    if collect_attentions:
        _set_attention_implementation(model, "eager")
    return model


def _unsupported_from_pretrained_keyword(error: TypeError) -> str | None:
    message = str(error)
    if "unexpected keyword argument" not in message:
        return None
    for keyword in ("dtype", "attn_implementation"):
        if f"'{keyword}'" in message or f'"{keyword}"' in message:
            return keyword
    return None


def _set_attention_implementation(model: Any, implementation: str) -> None:
    config = getattr(model, "config", None)
    if config is not None:
        if hasattr(config, "attn_implementation"):
            setattr(config, "attn_implementation", implementation)
        if hasattr(config, "_attn_implementation"):
            setattr(config, "_attn_implementation", implementation)

    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        if hasattr(generation_config, "attn_implementation"):
            setattr(generation_config, "attn_implementation", implementation)
        if hasattr(generation_config, "_attn_implementation"):
            setattr(generation_config, "_attn_implementation", implementation)


def _import_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised in real environment
        raise RuntimeError(
            "Transformers backend requires torch and transformers. Install with `uv sync --extra real`."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer
