import copy
import json
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class Layer:
    name: str
    kind: str
    weight: torch.Tensor
    bias: torch.Tensor
    post: list[str] = field(default_factory=list)

    def clone(self):
        return Layer(self.name, self.kind, self.weight.clone(), self.bias.clone(), list(self.post))


class Net:
    def __init__(self, layers):
        self.layers = [layer.clone() for layer in layers]

    def clone(self):
        return Net(self.layers)

    def __deepcopy__(self, memo):
        return self.clone()

    @property
    def layer_names(self):
        return [layer.name for layer in self.layers]

    def layer(self, name):
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(f"unknown layer {name!r}")

    def layer_index(self, name):
        for i, layer in enumerate(self.layers):
            if layer.name == name:
                return i
        raise KeyError(f"unknown layer {name!r}")

    def param_count(self):
        return sum(layer.weight.numel() + layer.bias.numel() for layer in self.layers)

    def forward(self, x):
        for layer in self.layers:
            if layer.kind == "conv2d":
                x = F.conv2d(x, layer.weight, layer.bias)
            elif layer.kind == "linear":
                if x.ndim > 2:
                    x = torch.flatten(x, 1)
                x = F.linear(x, layer.weight, layer.bias)
            else:
                raise ValueError(f"unknown layer kind {layer.kind!r}")
            for op in layer.post:
                if op == "maxpool2":
                    x = F.max_pool2d(x, 2, 2)
                elif op == "tanh":
                    x = torch.tanh(x)
                elif op == "relu":
                    x = F.relu(x)
                elif op == "flatten":
                    x = torch.flatten(x, 1)
                else:
                    raise ValueError(f"unknown post op {op!r}")
        return x

    def activations(self, x, layer_name, before_flatten=False):
        for layer in self.layers:
            if layer.kind == "conv2d":
                x = F.conv2d(x, layer.weight, layer.bias)
            else:
                if x.ndim > 2:
                    x = torch.flatten(x, 1)
                x = F.linear(x, layer.weight, layer.bias)
            for op in layer.post:
                if op == "maxpool2":
                    x = F.max_pool2d(x, 2, 2)
                elif op == "tanh":
                    x = torch.tanh(x)
                elif op == "relu":
                    x = F.relu(x)
                elif op == "flatten":
                    if not (before_flatten and layer.name == layer_name):
                        x = torch.flatten(x, 1)
            if layer.name == layer_name:
                return x
        raise KeyError(f"unknown layer {layer_name!r}")

    def state_tensors(self):
        out = {}
        for layer in self.layers:
            out[f"{layer.name}.weight"] = layer.weight.detach().cpu().contiguous()
            out[f"{layer.name}.bias"] = layer.bias.detach().cpu().contiguous()
        return out

    def arch_spec(self):
        return {
            "format": "weditor-net-v1",
            "layers": [
                {
                    "name": layer.name,
                    "kind": layer.kind,
                    "shape": list(layer.weight.shape),
                    "post": layer.post,
                }
                for layer in self.layers
            ],
        }

    def save(self, path):
        metadata = {"arch": json.dumps(self.arch_spec(), separators=(",", ":"))}
        save_file(self.state_tensors(), str(path), metadata=metadata)

    @classmethod
    def load(cls, path):
        tensors = load_file(str(path))
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            metadata = f.metadata()
        if not metadata or "arch" not in metadata:
            raise ValueError("safetensors file has no weditor architecture metadata")
        spec = json.loads(metadata["arch"])
        layers = []
        for item in spec["layers"]:
            name = item["name"]
            layers.append(
                Layer(
                    name=name,
                    kind=item["kind"],
                    weight=tensors[f"{name}.weight"].clone(),
                    bias=tensors[f"{name}.bias"].clone(),
                    post=list(item.get("post", [])),
                )
            )
        return cls(layers)


def cnn_s():
    def conv(name, cin, cout, kernel, post):
        return Layer(
            name,
            "conv2d",
            torch.empty(cout, cin, kernel, kernel),
            torch.empty(cout),
            post,
        )

    def linear(name, nin, nout, post):
        return Layer(name, "linear", torch.empty(nout, nin), torch.empty(nout), post)

    layers = [
        conv("conv1", 1, 8, 5, ["maxpool2", "tanh"]),
        conv("conv2", 8, 6, 5, ["maxpool2", "tanh"]),
        conv("conv3", 6, 4, 2, ["tanh", "flatten"]),
        linear("fc1", 36, 20, ["tanh"]),
        linear("fc2", 20, 10, []),
    ]
    for layer in layers:
        torch.nn.init.uniform_(layer.weight)
        layer.bias.fill_(0.01)
    return Net(layers)


def mlp(width=10):
    layers = [
        Layer("fc1", "linear", torch.empty(width, 784), torch.empty(width), ["relu"]),
        Layer("fc2", "linear", torch.empty(10, width), torch.empty(10), []),
    ]
    net = Net(layers)
    for layer in net.layers:
        torch.nn.init.kaiming_uniform_(layer.weight, a=5**0.5)
        fan_in = layer.weight.shape[1]
        bound = 1 / (fan_in**0.5) if fan_in > 0 else 0
        torch.nn.init.uniform_(layer.bias, -bound, bound)
    return net


def copy_net(net):
    return copy.deepcopy(net)
