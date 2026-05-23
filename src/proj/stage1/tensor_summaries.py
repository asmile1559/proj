from __future__ import annotations


def summarize_tensor(tensor: object, target_size: int) -> list[float]:
    values = _flatten_to_floats(tensor)
    if not values:
        return [0.0 for _ in range(target_size)]
    return _bucketize(values, target_size)


def _flatten_to_floats(value: object) -> list[float]:
    if hasattr(value, "detach"):
        tensor = value.detach().float().cpu().reshape(-1)
        return [float(item) for item in tensor.tolist()]
    if isinstance(value, (list, tuple)):
        flattened: list[float] = []
        for item in value:
            flattened.extend(_flatten_to_floats(item))
        return flattened
    try:
        return [float(value)]
    except (TypeError, ValueError):
        return []


def _bucketize(values: list[float], target_size: int) -> list[float]:
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    if len(values) >= target_size:
        bucket_size = len(values) / target_size
        output: list[float] = []
        for bucket_index in range(target_size):
            start = int(bucket_index * bucket_size)
            end = int((bucket_index + 1) * bucket_size)
            chunk = values[start:max(start + 1, end)]
            output.append(sum(chunk) / len(chunk))
        return output
    padded = list(values)
    while len(padded) < target_size:
        padded.append(0.0)
    return padded
