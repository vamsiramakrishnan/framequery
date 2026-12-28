"""Share exact video decoding and deterministic preprocessing across inference calls."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Any

from ._native import plan_batches

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class Consumer:
    """A frame request and a batched model. Reuse a transform object to share its work."""

    indices: Sequence[int]
    model: Callable[[Tensor], Any]
    transform: Callable[[Tensor], Tensor] | None = None


@dataclass(frozen=True, slots=True)
class BatchResult:
    """A bounded chunk. positions maps each result back to the named consumer's request."""

    name: str
    positions: tuple[int, ...]
    indices: tuple[int, ...]
    data: Any
    pts_seconds: Tensor


def _device(value):
    import torch

    device = torch.device(value)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda":
        raise ValueError("device must be cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. CPU fallback is disabled.")
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    if ordinal >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {ordinal} is unavailable")
    return torch.device("cuda", ordinal)


def open_decoder(source, *, device="cpu"):
    """Open exact-seeking, NCHW TorchCodec on a video source, or use an existing reader."""
    target = _device(device)
    if callable(getattr(source, "get_frames_at", None)):
        return source

    from torchcodec.decoders import VideoDecoder

    options = {
        "device": target,
        "num_ffmpeg_threads": 1,
        "dimension_order": "NCHW",
        "seek_mode": "exact",
    }
    if target.type == "cuda":
        from torchcodec.decoders import set_cuda_backend

        with set_cuda_backend("nvdec"):
            return VideoDecoder(source, **options)
    return VideoDecoder(source, **options)


def _verify_device(decoder, actual, target):
    if actual != target:
        raise RuntimeError(f"Decoder returned frames on {actual}, expected {target}")
    if target.type == "cuda":
        status = getattr(decoder, "cpu_fallback", None)
        if not getattr(status, "status_known", False) or bool(status):
            raise RuntimeError(
                f"Hardware decoding not confirmed. CPU fallback status was {status}"
            )


def decode_batch(decoder, indices: Sequence[int], *, device="cpu"):
    """Decode and verify the frame count, layout, timestamps and requested device."""
    target = _device(device)
    frames = decoder.get_frames_at(list(indices))
    _verify_device(decoder, frames.data.device, target)
    if frames.data.ndim != 4 or frames.data.shape[:2] != (len(indices), 3):
        raise ValueError("Expected NCHW RGB frames, one per requested index")
    if frames.pts_seconds.shape != (len(indices),):
        raise ValueError("Expected one timestamp per frame")
    return frames


def _take(tensor, offsets):
    """Avoid a gather for a complete batch or a consecutive slice."""
    import torch

    start = offsets[0]
    if all(i == start + j for j, i in enumerate(offsets)):
        return tensor.narrow(0, start, len(offsets))
    indices = torch.tensor(offsets, device=tensor.device, dtype=torch.long)
    if tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        # TorchCodec uses NHWC storage. Keep that layout for downstream kernels.
        return tensor.permute(0, 2, 3, 1).index_select(0, indices).permute(0, 3, 1, 2)
    return tensor.index_select(0, indices)


def _check_nested_device(output, device):
    import torch

    if isinstance(output, torch.Tensor):
        if output.device != device:
            raise RuntimeError(f"Model output on {output.device}, expected {device}")
    elif isinstance(output, Mapping):
        for item in output.values():
            _check_nested_device(item, device)
    elif isinstance(output, (tuple, list)):
        for item in output:
            _check_nested_device(item, device)


def _check_output(output, size, device):
    import torch

    if isinstance(output, torch.Tensor):
        if output.device != device:
            raise RuntimeError(f"Model output on {output.device}, expected {device}")
        if output.ndim and len(output) == size:
            return
    elif isinstance(output, Mapping) and output:
        for value in output.values():
            _check_output(value, size, device)
        return
    elif isinstance(output, (list, tuple)) and len(output) == size:
        if device.type == "cuda":
            _check_nested_device(output, device)
        return
    raise ValueError(
        "Model must return a batched tensor, mapping of batched outputs, or one item per input"
    )


def _split(output):
    if isinstance(output, Mapping):
        keys = list(output)
        columns = [_split(output[k]) for k in keys]
        return (
            dict(zip(keys, values, strict=True))
            for values in zip(*columns, strict=True)
        )
    if isinstance(output, (list, tuple)):
        return iter(output)
    return iter(output.unbind(0))


def _integer(value):
    if isinstance(value, bool):
        raise TypeError("Frame indices and batch_size must be integers, not booleans")
    return index(value)


def _groups(consumers, routes):
    grouped = {}
    for (name, consumer), positions in zip(consumers.items(), routes, strict=True):
        if positions:
            grouped.setdefault(id(consumer.transform), []).append(
                (name, consumer, positions)
            )
    return list(grouped.values())


def _dispatch(frames, ids, groups, limit):
    import torch

    # The torch decorator scopes inference mode to generator execution, excluding caller code.
    @torch.inference_mode()
    def compute():
        for gi, group in enumerate(groups):
            transform = group[0][1].transform
            columns = sorted({offset for _, _, routes in group for _, offset in routes})
            lookup = {offset: i for i, offset in enumerate(columns)}
            x = _take(frames.data, columns)
            # A transform may operate in place. Isolate its input from later groups.
            if gi + 1 < len(groups):
                x = x.clone()
            if transform is not None:
                x = transform(x)
                if (
                    not isinstance(x, torch.Tensor)
                    or x.ndim == 0
                    or len(x) != len(columns)
                ):
                    raise ValueError(
                        "Transform must return a tensor with one row per frame"
                    )
                if x.device != frames.data.device:
                    raise RuntimeError("Transform changed the requested device")
            for ci, (name, consumer, routes) in enumerate(group):
                for start in range(0, len(routes), limit):
                    positions, offsets = zip(
                        *routes[start : start + limit], strict=True
                    )
                    model_input = _take(x, [lookup[i] for i in offsets])
                    # Retained tensors and in-place models cannot affect a later consumer.
                    if ci + 1 < len(group) or len(routes) > limit:
                        model_input = model_input.clone()
                    output = consumer.model(model_input)
                    _check_output(output, len(positions), x.device)
                    yield BatchResult(
                        name,
                        positions,
                        tuple(ids[i] for i in offsets),
                        output,
                        _take(frames.pts_seconds, offsets).clone(),
                    )
                    del model_input, output
            del x

    return compute()


def iter_shared(
    source, consumers: Mapping[str, Consumer], *, batch_size: int = 32, device="cpu"
) -> Iterator[BatchResult]:
    """Stream frame-local model outputs. Calls are ordered for decoding, not by submission."""
    limit = _integer(batch_size)
    if limit <= 0:
        raise ValueError("batch_size must be positive")
    consumers = dict(consumers)
    requests = []
    for consumer in consumers.values():
        if not callable(consumer.model) or (
            consumer.transform is not None and not callable(consumer.transform)
        ):
            raise TypeError("Each model and any supplied transform must be callable")
        indices = [_integer(i) for i in consumer.indices]
        if any(i < 0 for i in indices):
            raise IndexError("Negative frame indices are not supported")
        requests.append(indices)
    target = _device(device)
    batches = plan_batches(requests, limit)
    if not batches:
        return
    decoder = open_decoder(source, device=target)
    if hasattr(decoder, "__len__") and batches[-1][0][-1] >= len(decoder):
        raise IndexError("A requested frame is beyond the end of the source")
    for ids, routes in batches:
        frames = decode_batch(decoder, ids, device=target)
        yield from _dispatch(frames, ids, _groups(consumers, routes), limit)
        del frames


def run_shared(
    source, consumers: Mapping[str, Consumer], *, batch_size: int = 32, device="cpu"
) -> dict[str, list[Any]]:
    """Collect outputs by consumer in original request order, including duplicate frames."""
    results = {
        name: [None] * len(consumer.indices) for name, consumer in consumers.items()
    }
    for batch in iter_shared(source, consumers, batch_size=batch_size, device=device):
        dest = results[batch.name]
        for slot, value in zip(batch.positions, _split(batch.data), strict=True):
            dest[slot] = value
    return results
