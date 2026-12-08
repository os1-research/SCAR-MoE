"""Plain LoRA baseline: low-rank updates on the dense projections of the decoder layers, attached through hooks.

The baseline the adapter is compared with at equal trainable size: same frozen backbone, same layers (by default
the upper half, where the adapter may act), no relay, no organs, no gate. Nothing in the backbone is modified;
the update of a projection `W` is added to its output by a forward hook

    y = W x + (alpha / r) * B (A x)        A: (r, in), B: (out, r), both float32, B = 0 at init

computed in float32 and cast back to the dtype of `y`, so a bfloat16 model keeps full-precision factors. `B = 0`
makes a fresh `PlainLoRA` an exact no-op. `merge_deltas()` gives the equivalent weight updates `dW`.

Targets (every `nn.Linear` found under these names in a decoder layer; missing ones are skipped):

    attn           self_attn.{q_proj, k_proj, v_proj, o_proj}                  (sparse-attention layers)
    deltanet       linear_attn.{in_proj_qkv, in_proj_z, out_proj}              (Gated DeltaNet layers)
    shared_expert  mlp.shared_expert.{gate_proj, up_proj, down_proj}           (every layer)

The routed experts are stacked tensors rather than `nn.Linear` modules and are left alone.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["CONFIG_NAME", "TARGETS", "WEIGHTS_NAME", "PlainLoRA"]

TARGETS: dict[str, tuple[str, ...]] = {
    "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "deltanet": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
    "shared_expert": ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"),
}
WEIGHTS_NAME = "plain_lora.safetensors"
CONFIG_NAME = "plain_lora.json"
FORMAT_VERSION = "1.0"
DEFAULT_RANK = 8


def _looks_like_decoder(module: nn.Module) -> bool:
    return isinstance(getattr(module, "layers", None), nn.ModuleList) and hasattr(module, "hyper_connection_mixer")


def find_decoder(model: nn.Module) -> nn.Module:
    """The Qwen4 text decoder inside `model` (or `model` itself): the module with `.layers` and
    `.hyper_connection_mixer`. Uses the adapter's own locator when it can be imported, so both attach to the same
    module, and an equivalent attribute search otherwise (the baseline must work without the adapter runtime)."""
    try:
        from ..backbone import find_decoder as locate
    except Exception:  # noqa: BLE001 - any import problem of the runtime package means "search yourself"
        locate = None
    if locate is not None:
        return locate(model)
    if not isinstance(model, nn.Module):
        raise TypeError(f"expected a torch module, got {type(model).__name__}")
    candidates = [module for module in model.modules() if _looks_like_decoder(module)]
    named = [module for module in candidates if type(module).__name__ == "Qwen4MoeTextModel"]
    pool = named or candidates
    if len(pool) != 1:
        raise TypeError(
            f"{type(model).__name__}: expected exactly one text decoder (a sub-module with `.layers` and "
            f"`.hyper_connection_mixer`), found {len(pool)}"
        )
    return pool[0]


def _module_device(module: nn.Module) -> torch.device:
    execution = getattr(getattr(module, "_hf_hook", None), "execution_device", None)  # accelerate dispatch
    if execution is not None:
        return torch.device(execution)
    for parameter in module.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cpu")


def _resolve(root: nn.Module, path: str) -> nn.Module | None:
    module: Any = root
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module if isinstance(module, nn.Module) else None


class PlainLoRA(nn.Module):
    """Hook-based LoRA on the `nn.Linear` projections of the decoder layers of a Qwen4 MoE model.

    model:         the backbone (`Qwen4MoeForCausalLM`, the multimodal wrapper, or the text decoder). It is never
                   registered as a sub-module: `parameters()` / `state_dict()` are the LoRA factors only.
    rank:          rank of every update. Give either `rank` or `target_params` (default rank 8).
    target_params: trainable-parameter budget; the rank whose total is closest to it is used (`match_params`).
    layers:        decoder layer indices (default: the upper half, `num_layers // 2 .. num_layers - 1`, which is
                   the adapter's default `l_start`).
    targets:       groups of `TARGETS` to adapt.
    alpha:         scale numerator; the update is multiplied by `alpha / rank` (default `2 * rank`, i.e. 2.0).
    seed:          seed of the `A` initialisation (Kaiming uniform, as in the LoRA reference code); `B` is zero.

    Use `with lora.active(): ...` around forwards / `generate` (hooks on, backbone frozen), or `attach()` /
    `detach()` for a longer span. Outside, the model is untouched.
    """

    def __init__(
        self,
        model: nn.Module,
        rank: int | None = None,
        target_params: int | None = None,
        layers: Iterable[int] | None = None,
        targets: Sequence[str] = ("attn", "deltanet", "shared_expert"),
        *,
        alpha: float | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.__dict__["_model"] = model  # a plain attribute: never a registered sub-module
        if rank is not None and target_params is not None:
            raise ValueError("give either rank or target_params, not both")
        self.targets = tuple(targets)
        modules, self.layers, self._prefix = self._discover(model, layers, self.targets)
        per_rank = sum(linear.in_features + linear.out_features for linear in modules.values())
        if rank is None:
            rank = self._closest_rank(per_rank, target_params) if target_params is not None else DEFAULT_RANK
        if int(rank) < 1:
            raise ValueError(f"rank must be at least 1, got {rank}")
        self.rank = int(rank)
        self.alpha = float(alpha) if alpha is not None else 2.0 * self.rank
        self.seed = int(seed)
        self.module_names = list(modules)  # relative to the decoder: `layers.<i>.<path>`
        self.__dict__["_modules_by_name"] = modules
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        generator = torch.Generator().manual_seed(self.seed)
        for name, linear in modules.items():
            device = _module_device(linear)
            a = torch.empty(self.rank, linear.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
            self.A[self._key(name)] = nn.Parameter(a.to(device))
            self.B[self._key(name)] = nn.Parameter(
                torch.zeros(linear.out_features, self.rank, dtype=torch.float32, device=device)
            )
        self._handles: list[Any] = []
        self._frozen: list[nn.Parameter] = []
        self._depth = 0

    # ------------------------------------------------------------------ construction helpers
    @staticmethod
    def _key(name: str) -> str:
        return name.replace(".", "__")

    @staticmethod
    def _closest_rank(per_rank: int, target_params: int) -> int:
        if target_params < 1:
            raise ValueError("target_params must be positive")
        low = max(1, int(target_params) // per_rank)
        return low if abs(low * per_rank - target_params) <= abs((low + 1) * per_rank - target_params) else low + 1

    @staticmethod
    def _discover(
        model: nn.Module, layers: Iterable[int] | None, targets: Sequence[str]
    ) -> tuple[dict[str, nn.Linear], list[int], str]:
        unknown = [target for target in targets if target not in TARGETS]
        if unknown or not targets:
            raise ValueError(f"unknown LoRA targets {unknown}; choose from {sorted(TARGETS)}")
        decoder = find_decoder(model)
        count = len(decoder.layers)
        configured = getattr(getattr(decoder, "config", None), "num_hidden_layers", None)
        if isinstance(configured, int):
            count = min(count, configured)
        chosen = list(range(count // 2, count)) if layers is None else sorted({int(layer) for layer in layers})
        bad = [layer for layer in chosen if not 0 <= layer < count]
        if bad or not chosen:
            raise ValueError(f"layer indices {bad or chosen} are outside 0..{count - 1}")
        modules: dict[str, nn.Linear] = {}
        for index in chosen:
            for target in targets:
                for path in TARGETS[target]:
                    module = _resolve(decoder.layers[index], path)
                    if isinstance(module, nn.Linear):
                        modules[f"layers.{index}.{path}"] = module
        if not modules:
            raise ValueError(f"no nn.Linear module matches targets {tuple(targets)} in layers {chosen}")
        prefix = next((name for name, module in model.named_modules() if module is decoder), "")
        return modules, chosen, prefix

    @classmethod
    def match_params(
        cls,
        model: nn.Module,
        target_params: int,
        layers: Iterable[int] | None = None,
        targets: Sequence[str] = ("attn", "deltanet", "shared_expert"),
    ) -> int:
        """Rank whose number of trainable parameters is closest to `target_params` for these layers / targets."""
        modules, _, _ = cls._discover(model, layers, tuple(targets))
        return cls._closest_rank(
            sum(linear.in_features + linear.out_features for linear in modules.values()), target_params
        )

    # ------------------------------------------------------------------ properties
    @property
    def model(self) -> nn.Module:
        return self.__dict__["_model"]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def is_attached(self) -> bool:
        return bool(self._handles)

    def full_name(self, name: str) -> str:
        """Name of a target module relative to `model` (what `model.get_submodule` takes)."""
        return f"{self._prefix}.{name}" if self._prefix else name

    def extra_repr(self) -> str:
        return (
            f"rank={self.rank}, alpha={self.alpha:g}, layers={self.layers[0]}..{self.layers[-1]}, "
            f"targets={self.targets}, "
            f"modules={len(self.module_names)}, parameters={self.num_parameters}"
        )

    # ------------------------------------------------------------------ hooks
    def _hook(self, key: str, module: nn.Module, inputs: tuple[Any, ...], output: Tensor) -> Tensor:
        x = inputs[0]
        a, b = self.A[key], self.B[key]
        if a.device != x.device:  # follow the layer (accelerate dispatch, a model moved after construction)
            a.data, b.data = a.data.to(x.device), b.data.to(x.device)
            if a.grad is not None:
                a.grad.data = a.grad.data.to(x.device)
            if b.grad is not None:
                b.grad.data = b.grad.data.to(x.device)
        update = F.linear(F.linear(x.to(a.dtype), a), b) * self.scale
        return output + update.to(output.dtype)

    def attach(self) -> PlainLoRA:
        """Install the hooks and freeze the backbone (its `requires_grad` flags are restored by `detach`).
        Calls nest: the hooks stay until the outermost `detach`."""
        if self._depth == 0:
            self._frozen = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
            for parameter in self._frozen:
                parameter.requires_grad_(False)
            for name, module in self.__dict__["_modules_by_name"].items():
                key = self._key(name)
                self._handles.append(module.register_forward_hook(lambda m, i, o, key=key: self._hook(key, m, i, o)))
        self._depth += 1
        return self

    def detach(self) -> None:
        """Undo one `attach`; the last one removes every hook and unfreezes what `attach` froze."""
        if self._depth == 0:
            return
        self._depth -= 1
        if self._depth == 0:
            for handle in self._handles:
                handle.remove()
            self._handles = []
            for parameter in self._frozen:
                parameter.requires_grad_(True)
            self._frozen = []

    @contextmanager
    def active(self) -> Iterator[PlainLoRA]:
        """Context manager: the model runs with the LoRA updates inside the block (`HFSystem(activate=lora.active)`)."""
        self.attach()
        try:
            yield self
        finally:
            self.detach()

    # ------------------------------------------------------------------ export / persistence
    def merge_deltas(self) -> dict[str, Tensor]:
        """Weight updates `dW = (alpha / r) * B @ A`, one `(out_features, in_features)` float32 tensor per target
        module, keyed by the module's name in `model` (`model.get_submodule(name).weight + dW` is the merged weight)."""
        with torch.no_grad():
            return {
                self.full_name(name): (self.B[self._key(name)] @ self.A[self._key(name)]) * self.scale
                for name in self.module_names
            }

    def config_dict(self) -> dict[str, Any]:
        model = self.model
        return {
            "format": FORMAT_VERSION,
            "kind": "plain_lora",
            "rank": self.rank,
            "alpha": self.alpha,
            "layers": list(self.layers),
            "targets": list(self.targets),
            "seed": self.seed,
            "modules": list(self.module_names),
            "num_parameters": self.num_parameters,
            "base": getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__,
        }

    def save(self, path: str | Path) -> Path:
        """Write `plain_lora.safetensors` (tensors `<module>.lora_A`, `<module>.lora_B`) and `plain_lora.json` into
        the directory `path` (created if needed); returns the directory."""
        from safetensors.torch import save_file

        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name in self.module_names:
            tensors[f"{name}.lora_A"] = self.A[self._key(name)].detach().to("cpu", torch.float32).contiguous()
            tensors[f"{name}.lora_B"] = self.B[self._key(name)].detach().to("cpu", torch.float32).contiguous()
        save_file(tensors, str(directory / WEIGHTS_NAME), metadata={"format": "pt", "kind": "plain_lora"})
        (directory / CONFIG_NAME).write_text(
            json.dumps(self.config_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, model: nn.Module, path: str | Path) -> PlainLoRA:
        """Rebuild a saved `PlainLoRA` on `model` (not attached). The model must have the saved target modules."""
        from safetensors.torch import load_file

        directory = Path(path)
        config = json.loads((directory / CONFIG_NAME).read_text(encoding="utf-8"))
        if config.get("kind") != "plain_lora":
            raise ValueError(f"{directory / CONFIG_NAME} does not describe a plain LoRA")
        lora = cls(
            model,
            rank=config["rank"],
            layers=config["layers"],
            targets=config["targets"],
            alpha=config["alpha"],
            seed=config.get("seed", 0),
        )
        if lora.module_names != list(config["modules"]):
            missing = sorted(set(config["modules"]) ^ set(lora.module_names))
            raise ValueError(f"the model does not have the saved LoRA target modules (differences: {missing[:4]})")
        tensors = load_file(str(directory / WEIGHTS_NAME))
        expected = {f"{name}.lora_{side}" for name in lora.module_names for side in "AB"}
        if set(tensors) != expected:
            raise ValueError(f"{directory / WEIGHTS_NAME} does not hold exactly the tensors of the saved modules")
        with torch.no_grad():
            for name in lora.module_names:
                for side, store in (("A", lora.A), ("B", lora.B)):
                    parameter, tensor = store[cls._key(name)], tensors[f"{name}.lora_{side}"]
                    if tensor.shape != parameter.shape:
                        raise ValueError(
                            f"{name}.lora_{side}: saved shape {tuple(tensor.shape)}, "
                            f"model needs {tuple(parameter.shape)}"
                        )
                    parameter.copy_(tensor.to(parameter.device, parameter.dtype))
        return lora
