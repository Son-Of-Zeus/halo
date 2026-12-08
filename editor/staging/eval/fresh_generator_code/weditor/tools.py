import json
import math

import torch

from weditor.data import load_mnist
from weditor.domains import get_domain


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "describe_network", "description": "Describe the current editing task, the network architecture, the meaning of its inputs and outputs, and the budgets that remain. Units are output channels for conv layers and rows for linear layers.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "weight_stats", "description": "Get columnar summary statistics for every unit in one layer; each stat key is returned once with one array of per-unit values. A unit is an output channel for a conv layer or a row for a linear layer. Incoming weights are the unit's flattened weight row; for conv they contain in_ch*kh*kw numbers ordered by input channel, kernel row, and kernel column.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Name of the layer to inspect, exactly as shown by describe_network."}}, "required": ["layer"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_weights", "description": "Read a contiguous window of incoming weights, plus biases, for one or more units in columnar arrays: units, bias, and weights rows. Incoming weights are flattened in input-channel, kernel-row, kernel-column order for conv units, or input-row order for linear units. The total number of returned numbers, including biases, must be at most 256.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Name of the layer to read."}, "units": {"type": "array", "items": {"type": "integer"}, "description": "Unit indices to read. Units are output channels for conv layers and rows for linear layers."}, "start": {"type": "integer", "default": 0, "description": "Zero-based start position inside each unit's flattened incoming-weight row."}, "count": {"type": "integer", "description": "Number of incoming weights to read for each unit."}}, "required": ["layer", "units", "count"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "write_weights", "description": "Write numbers into weights or biases. For field=weight, values replace unit `unit`'s flattened incoming weights beginning at `start`. For field=bias, values replace consecutive entries bias[unit:unit+len(values)] and `start` must be zero or omitted. At most 256 numbers may be written per call.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Name of the layer to edit."}, "unit": {"type": "integer", "description": "For weights, the unit whose incoming-weight row is edited. For biases, the first bias index to write."}, "values": {"type": "array", "items": {"type": "number"}, "description": "Finite numbers to write, in storage order."}, "start": {"type": "integer", "default": 0, "description": "Zero-based start position in the flattened incoming-weight row. Only valid for field=weight; it must be zero for field=bias."}, "field": {"type": "string", "enum": ["weight", "bias"], "default": "weight", "description": "Choose whether to write incoming weights or consecutive bias entries."}}, "required": ["layer", "unit", "values"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "transform_units", "description": "Negate, scale, or zero weights for whole units. Units are output channels for conv layers and rows for linear layers. side=in edits each unit's incoming weights and its bias. side=out edits only the weights in the next layer that read those units; it is an error on the last layer.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Name of the layer containing the units."}, "units": {"type": "array", "items": {"type": "integer"}, "description": "Unit indices to transform."}, "op": {"type": "string", "enum": ["negate", "scale", "zero"], "description": "negate multiplies by -1, scale multiplies by factor, and zero sets values to zero."}, "factor": {"type": "number", "default": 1.0, "description": "Multiplicative factor used only when op=scale."}, "side": {"type": "string", "enum": ["in", "out"], "default": "in", "description": "in edits incoming weights and bias; out edits next-layer weights that read the units."}}, "required": ["layer", "units", "op"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "permute_units", "description": "Permute the units of one layer. The semantics are: new unit i becomes old unit order[i], including its incoming weights and bias. For a hidden layer, the corresponding input weights of the next layer move with the units, so the network function is preserved. For the last layer, the output units themselves are reordered, which changes the meaning of outputs.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Name of the layer to permute."}, "order": {"type": "array", "items": {"type": "integer"}, "description": "A complete permutation. new unit i = old unit order[i]."}}, "required": ["layer", "order"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "add_units", "description": "Append zero-connected units to a hidden layer. New units receive zero incoming weights and zero bias, and the next layer receives zero weights reading them, so they initially do not change the function. The last layer cannot grow. If the task has a size limit, exceeding it is an error.", "parameters": {"type": "object", "properties": {"layer": {"type": "string", "description": "Hidden layer to grow."}, "n": {"type": "integer", "description": "Positive number of units to append."}}, "required": ["layer", "n"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_target", "description": "Run the current network on visible probe inputs. Probe inputs are the only data reachable through tools; hidden grading data can never be read. For MNIST, probe_ids select zero-based probe rows, label selects the first n probe rows with that true digit label, and otherwise rows are selected by offset and n. For CartPole, either probe_ids or explicit states may be supplied. At most 64 inputs and 50 run_target calls are allowed. The result includes accuracy or actions, prediction counts, up to 8 examples, and optional per-unit post-activation mean and standard deviation.", "parameters": {"type": "object", "properties": {"probe_ids": {"type": "array", "items": {"type": "integer"}, "description": "Zero-based indices into the visible probe pool."}, "states": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "CartPole-only explicit input states, each a list of 4 numbers."}, "label": {"type": "integer", "description": "MNIST-only digit label used to select probe inputs."}, "n": {"type": "integer", "default": 32, "description": "Maximum number of inputs to select when probe_ids or states are not supplied."}, "offset": {"type": "integer", "default": 0, "description": "Zero-based offset used by label-based and default selection."}, "examples": {"type": "integer", "default": 4, "description": "Number of per-input examples to include, from 0 to 8."}, "layer": {"type": "string", "description": "Optional layer for per-unit activation mean and standard deviation."}}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_episodes", "description": "CartPole policy tasks only. Run complete episodes with the current edited policy, using probe environment seeds in order and continuing across calls. At most 20 episodes are available in one task. Returns each episode's return, length, number of steps where the task rule condition held, and number of rule breaks. MNIST tasks refuse this tool.", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "description": "Positive number of episodes to run, subject to the 20-episode task budget."}}, "required": ["n"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "reset", "description": "Restore the network to the exact network given at the start of the episode. This does not restore consumed tool-call, run-target, input, or episode budgets.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "submit", "description": "Finish the episode. The grader runs outside this environment after submission, and the tool result never contains the score.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
]


def _jsonable(x):
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class Env:
    def __init__(self, task, net, budgets=None, probe=None):
        self.task = task
        self.net = net.clone()
        self.initial_net = net.clone()
        self.budgets = {"calls": 40, "run_target": 50, "inputs": 64, "numbers": 256, "episodes": 20}
        if budgets:
            self.budgets.update(budgets)
        self.calls_used = 0
        self.run_target_used = 0
        self.episodes_used = 0
        self.episode_seed_cursor = 0
        self.done = False
        self.log = []
        domain_name = getattr(task, "domain", None) if not isinstance(task, dict) else task.get("domain", "mnist")
        self.domain_obj = get_domain(domain_name)
        self.domain = self.domain_obj.name
        if probe is not None:
            self.probe = probe
        else:
            self.probe = self.domain_obj.probe(task)

    def _layer(self, name):
        try:
            return self.net.layer(name)
        except Exception:
            raise ValueError(f"unknown layer {name!r}")

    def _idx(self, name):
        return self.net.layer_index(name)

    def _units(self, layer):
        return int(layer.weight.shape[0])

    def _validate_units(self, layer, units):
        if not isinstance(units, list) or not units or not all(isinstance(u, int) for u in units):
            raise ValueError("units must be a non-empty list of integers")
        n = self._units(layer)
        if any(u < 0 or u >= n for u in units):
            raise ValueError(f"unit index outside 0..{n-1}")
        if len(set(units)) != len(units):
            raise ValueError("units contain duplicates")

    def _input_positions(self, cur_layer, next_layer, unit):
        if cur_layer.kind == "linear":
            return [unit]
        if next_layer.kind == "conv2d":
            return [unit]
        channels = int(cur_layer.weight.shape[0])
        fan_in = int(next_layer.weight.shape[1])
        if fan_in % channels:
            raise ValueError("flattened fan-in is not divisible by channel count")
        spatial = fan_in // channels
        return [unit * spatial + j for j in range(spatial)]

    def _mutate_outgoing(self, layer, units, fn):
        idx = self._idx(layer.name)
        if idx + 1 >= len(self.net.layers):
            raise ValueError("last layer has no outgoing weights")
        nxt = self.net.layers[idx + 1]
        with torch.no_grad():
            for unit in units:
                positions = self._input_positions(layer, nxt, unit)
                if nxt.kind == "conv2d":
                    for p in positions:
                        fn(nxt.weight[:, p, :, :])
                else:
                    for p in positions:
                        fn(nxt.weight[:, p])

    def describe_network(self):
        layers = []
        for layer in self.net.layers:
            layers.append({
                "name": layer.name,
                "kind": layer.kind,
                "shape": list(layer.weight.shape),
                "post": layer.post,
            })
        return {
            "task": getattr(self.task, "task_text", None) or (self.task.get("task_text") if isinstance(self.task, dict) else str(self.task)),
            "layers": layers,
            "param_count": self.net.param_count(),
            "input": self.domain_obj.input_description,
            "output": self.domain_obj.output_description,
            "budgets_left": {
                "calls": self.budgets["calls"] - self.calls_used,
                "run_target": self.budgets["run_target"] - self.run_target_used,
                "inputs_per_run_target": self.budgets["inputs"],
                "numbers_per_read_write": self.budgets["numbers"],
                "episodes": self.budgets["episodes"] - self.episodes_used,
            },
        }

    def weight_stats(self, layer):
        layer = self._layer(layer)
        rows = layer.weight.detach().flatten(1).float()
        out = {"layer": layer.name, "units": [], "norm": [], "mean": [], "min": [], "max": [], "pos": [], "neg": [], "bias": []}
        for i in range(rows.shape[0]):
            w = rows[i]
            out["units"].append(i)
            out["norm"].append(round(float(torch.linalg.vector_norm(w)), 4))
            out["mean"].append(round(float(w.mean()), 4))
            out["min"].append(round(float(w.min()), 4))
            out["max"].append(round(float(w.max()), 4))
            out["pos"].append(int((w > 0).sum()))
            out["neg"].append(int((w < 0).sum()))
            out["bias"].append(round(float(layer.bias[i]), 4))
        return out

    def read_weights(self, layer, units, start=0, count=None):
        layer = self._layer(layer)
        self._validate_units(layer, units)
        if not isinstance(start, int) or not isinstance(count, int) or start < 0 or count <= 0:
            raise ValueError("start must be a nonnegative integer and count a positive integer")
        rows = layer.weight.detach().flatten(1)
        if start + count > rows.shape[1]:
            raise ValueError("weight window outside row")
        if len(units) * (count + 1) > self.budgets["numbers"]:
            raise ValueError(f"too many numbers in one call (limit {self.budgets['numbers']})")
        return {
            "layer": layer.name,
            "start": start,
            "count": count,
            "units": units,
            "bias": [round(float(layer.bias[u]), 3) for u in units],
            "weights": [[round(float(v), 3) for v in rows[u, start : start + count]] for u in units],
        }

    def write_weights(self, layer, unit, values, start=0, field="weight"):
        layer = self._layer(layer)
        if not isinstance(unit, int) or unit < 0 or unit >= self._units(layer):
            raise ValueError("invalid unit")
        if not isinstance(start, int) or start < 0 or not isinstance(values, list) or not values:
            raise ValueError("invalid start or values")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError("values must be finite numbers")
        if len(values) > self.budgets["numbers"]:
            raise ValueError(f"too many numbers in one call (limit {self.budgets['numbers']})")
        vals = torch.tensor(values, dtype=layer.weight.dtype)
        with torch.no_grad():
            if field == "weight":
                rows = layer.weight.flatten(1)
                if start + len(values) > rows.shape[1]:
                    raise ValueError("weight window outside row")
                rows[unit, start : start + len(values)] = vals
            elif field == "bias":
                if start != 0:
                    raise ValueError("start must be 0 for field=bias")
                if unit + len(values) > layer.bias.numel():
                    raise ValueError("bias window outside layer")
                layer.bias[unit : unit + len(values)] = vals
            else:
                raise ValueError("field must be weight or bias")
        return {"written": len(values), "layer": layer.name, "field": field}

    def transform_units(self, layer, units, op, factor=1.0, side="in"):
        layer = self._layer(layer)
        self._validate_units(layer, units)
        if op not in {"negate", "scale", "zero"}:
            raise ValueError("op must be negate, scale, or zero")
        if side not in {"in", "out"}:
            raise ValueError("side must be in or out")
        if not isinstance(factor, (int, float)) or not math.isfinite(factor):
            raise ValueError("factor must be finite")

        def apply(t):
            if op == "negate":
                t.mul_(-1)
            elif op == "scale":
                t.mul_(float(factor))
            else:
                t.zero_()

        with torch.no_grad():
            if side == "in":
                for u in units:
                    apply(layer.weight[u])
                    apply(layer.bias[u : u + 1])
            else:
                self._mutate_outgoing(layer, units, apply)
        return {"transformed": {"layer": layer.name, "units": units, "op": op, "factor": factor, "side": side}}

    def permute_units(self, layer, order):
        layer = self._layer(layer)
        n = self._units(layer)
        if sorted(order) != list(range(n)):
            raise ValueError("order must be a permutation of all units")
        idx = self._idx(layer.name)
        with torch.no_grad():
            layer.weight.copy_(layer.weight[order])
            layer.bias.copy_(layer.bias[order])
            if idx + 1 < len(self.net.layers):
                nxt = self.net.layers[idx + 1]
                if layer.kind == "linear" or nxt.kind == "conv2d":
                    nxt.weight.copy_(nxt.weight[:, order, ...] if nxt.kind == "conv2d" else nxt.weight[:, order])
                else:
                    channels = n
                    spatial = nxt.weight.shape[1] // channels
                    cols = []
                    for old_unit in order:
                        cols.extend(range(old_unit * spatial, (old_unit + 1) * spatial))
                    nxt.weight.copy_(nxt.weight[:, cols])
        return {"permuted": layer.name, "order": order}

    def _probe_unit_means(self, layer_name, units):
        x, _ = self.probe
        with torch.inference_mode():
            act = self.net.activations(x, layer_name, before_flatten=True)
        if act.ndim == 4:
            means = act.mean(dim=(0, 2, 3))
        else:
            act = act.flatten(1)
            means = act.mean(dim=0)
        return means[units].detach().clone()

    def _probe_position_means(self, layer_name):
        x, _ = self.probe
        with torch.inference_mode():
            act = self.net.activations(x, layer_name, before_flatten=True)
        return act.flatten(1).mean(dim=0).detach().clone()

    def add_units(self, layer, n):
        layer = self._layer(layer)
        idx = self._idx(layer.name)
        if idx + 1 >= len(self.net.layers):
            raise ValueError("cannot add units to the last layer")
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")
        limit = getattr(self.task, "size_limit", None) if not isinstance(self.task, dict) else self.task.get("size_limit")
        if limit is not None and self._units(layer) + n > int(limit):
            raise ValueError(f"size limit {limit} would be exceeded")
        old = self._units(layer)
        nxt = self.net.layers[idx + 1]
        with torch.no_grad():
            layer.weight = torch.cat([layer.weight, torch.zeros(n, *layer.weight.shape[1:], dtype=layer.weight.dtype)], 0)
            layer.bias = torch.cat([layer.bias, torch.zeros(n, dtype=layer.bias.dtype)], 0)
            if layer.kind == "linear" or nxt.kind == "conv2d":
                shape = list(nxt.weight.shape)
                shape[1] = n
                zeros = torch.zeros(*shape, dtype=nxt.weight.dtype)
                nxt.weight = torch.cat([nxt.weight, zeros], 1)
            else:
                fan_in = nxt.weight.shape[1]
                spatial = fan_in // old
                zeros = torch.zeros(nxt.weight.shape[0], n * spatial, dtype=nxt.weight.dtype)
                nxt.weight = torch.cat([nxt.weight, zeros], 1)
        return {"added": {"layer": layer.name, "n": n, "units": old + n}}

    def run_target(self, probe_ids=None, states=None, label=None, n=32, offset=0, examples=4, layer=None):
        return self.domain_obj.run_target(
            self,
            probe_ids=probe_ids,
            states=states,
            label=label,
            n=n,
            offset=offset,
            examples=examples,
            layer=layer,
        )

    def run_episodes(self, n):
        if self.domain != "cartpole":
            raise ValueError("run_episodes is only available for CartPole policy tasks")
        return self.domain_obj.run_episodes(self, n)

    def reset(self):
        self.net = self.initial_net.clone()
        return {"reset": True}

    def submit(self):
        return {"submitted": True}

    def call(self, name, args=None):
        args = args or {}
        done = False
        try:
            if self.done:
                raise ValueError("episode is already done")
            if self.calls_used >= self.budgets["calls"] and name != "submit":
                raise ValueError("tool-call budget exhausted")
            if name == "run_target" and self.run_target_used >= self.budgets["run_target"]:
                raise ValueError("run_target budget exhausted")
            if not isinstance(args, dict):
                raise ValueError("args must be an object")
            methods = {
                "describe_network": self.describe_network,
                "weight_stats": self.weight_stats,
                "read_weights": self.read_weights,
                "write_weights": self.write_weights,
                "transform_units": self.transform_units,
                "permute_units": self.permute_units,
                "add_units": self.add_units,
                "run_target": self.run_target,
                "run_episodes": self.run_episodes,
                "reset": self.reset,
                "submit": self.submit,
            }
            if name not in methods:
                raise ValueError(f"unknown tool {name!r}")
            result = methods[name](**args)
            self.calls_used += 1
            if name == "run_target":
                self.run_target_used += 1
            if name == "submit":
                self.done = True
                done = True
            text = json.dumps(_jsonable(result), sort_keys=True, separators=(",", ":"))
        except Exception as exc:
            text = json.dumps({"error": str(exc)}, separators=(",", ":"))
            done = False
        self.log.append({"name": name, "args": args, "result": text, "calls_used": self.calls_used, "run_target_used": self.run_target_used})
        return text, done
