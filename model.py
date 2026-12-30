import torch
import torch.nn.functional as F
from torch import nn

from dde import solve
from transport import CachedChebConv, LocalMemoryModule, Transport


class AGCN(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights = nn.Parameter(
            torch.FloatTensor(cheb_k * dim_in, dim_out)
        )
        self.bias = nn.Parameter(torch.FloatTensor(dim_out))
        nn.init.xavier_normal_(self.weights)
        nn.init.constant_(self.bias, val=0)

    def forward(self, x, supports):
        if len(supports) != 1:
            raise ValueError("Expected one adaptive graph")
        x_g = []
        support_set = []
        for support in supports:
            support_ks = [torch.eye(support.shape[0]).to(support.device), support]
            for _ in range(2, self.cheb_k):
                support_ks.append(torch.matmul(2 * support, support_ks[-1]) - support_ks[-2])
            support_set.extend(support_ks)
        for support in support_set:
            x_g.append(torch.einsum("nm,bmc->bnc", support, x))
        x_g = torch.cat(x_g, dim=-1)
        x_gconv = torch.einsum("bni,io->bno", x_g, self.weights) + self.bias
        return x_gconv


class AGCRNCell(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AGCN(dim_in + self.hidden_dim, 2 * dim_out, cheb_k)
        self.update = AGCN(dim_in + self.hidden_dim, dim_out, cheb_k)

    def forward(self, x, state, supports):
        state = state.to(x.device)
        input_and_state = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(self.gate(input_and_state, supports))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, supports))
        h = r * state + (1 - r) * hc
        return h

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)


class STEncoder(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, num_layers):
        super().__init__()
        assert num_layers >= 1, "At least one DCRNN layer in the Encoder."
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(AGCRNCell(node_num, dim_in, dim_out, cheb_k))
        for _ in range(1, num_layers):
            self.dcrnn_cells.append(AGCRNCell(node_num, dim_out, dim_out, cheb_k))

    def forward(self, x, init_state, supports):
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1]
        current_inputs = x
        output_hidden = []
        for i in range(self.num_layers):
            state = init_state[i]
            inner_states = []
            for t in range(seq_length):
                state = self.dcrnn_cells[i](current_inputs[:, t, :, :], state, supports)
                inner_states.append(state)
            output_hidden.append(state)
            current_inputs = torch.stack(inner_states, dim=1)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.dcrnn_cells[i].init_hidden_state(batch_size))
        return init_states


class STDecoder(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, num_layers):
        super().__init__()
        assert num_layers >= 1, "At least one DCRNN layer in the Decoder."
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(AGCRNCell(node_num, dim_in, dim_out, cheb_k))
        for _ in range(1, num_layers):
            self.dcrnn_cells.append(AGCRNCell(node_num, dim_out, dim_out, cheb_k))

    def forward(self, xt, init_state, supports):
        assert xt.shape[1] == self.node_num and xt.shape[2] == self.input_dim
        current_inputs = xt
        output_hidden = []
        for i in range(self.num_layers):
            state = self.dcrnn_cells[i](current_inputs, init_state[i], supports)
            output_hidden.append(state)
            current_inputs = state
        return current_inputs, output_hidden


def hidden_mlp(inputs, width, outputs, norm, activation="gelu"):
    if norm not in ("none", "pre_activation", "post_activation"):
        raise ValueError(f"Unknown normalization placement: {norm}")
    activations = {"gelu": nn.GELU, "silu": nn.SiLU}
    if activation not in activations:
        raise ValueError(f"Unknown activation: {activation}")
    layers = [nn.Linear(inputs, width)]
    if norm == "pre_activation":
        layers.append(nn.LayerNorm(width))
    layers.append(activations[activation]())
    if norm == "post_activation":
        layers.append(nn.LayerNorm(width))
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)


class DelayField(nn.Module):
    def __init__(
        self,
        num_nodes,
        edge_index,
        edge_attr,
        hidden,
        ycov_dim,
        source_hidden=64,
        source_norm="none",
    ):
        super().__init__()
        if source_norm not in ("none", "pre_activation"):
            raise ValueError(f"Unknown source normalization: {source_norm}")
        self.source = hidden_mlp(hidden + ycov_dim, source_hidden, hidden, source_norm)
        self.diff_cheb_conv = self.layers(hidden, "sym")
        self.adv_cheb_conv = self.layers(hidden, "rw")
        src, dst = torch.as_tensor(edge_index, dtype=torch.long)
        distance = torch.as_tensor(edge_attr[:, 1], dtype=torch.float64)
        sigma = distance.std(unbiased=False)
        if not torch.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid Gaussian bandwidth")
        w = torch.exp(-(distance / sigma).square()).float()
        self.register_buffer("diff_weights", w, persistent=False)
        self.diff_sigma_km = float(sigma)
        deg = w.new_zeros(num_nodes).scatter_add_(0, src, w)
        inv = deg.rsqrt().masked_fill(deg == 0, 0)
        op = w.new_zeros((num_nodes, num_nodes))
        op[dst, src] = -(inv[src] * w * inv[dst])
        self.register_buffer("diff_op", op, persistent=False)

    @staticmethod
    def layers(hidden, normalization):
        return nn.ModuleList(
            CachedChebConv(i, o, K=3, normalization=normalization)
            for i, o in [(hidden, hidden)] * 3
        )

    @staticmethod
    def propagate(x, op, layers):
        x = torch.tanh(layers[0](x, op))
        x = torch.tanh(layers[1](x, op)) + x
        return layers[2](x, op)

    def forward(self, current, delayed, adv_op, weather):
        diff = self.propagate(current, self.diff_op, self.diff_cheb_conv)
        adv = self.propagate(delayed, adv_op, self.adv_cheb_conv)
        source = self.source(torch.cat((current, weather), dim=-1))
        return 0.1 * diff + adv + source


class Model(nn.Module):
    def __init__(
        self,
        adj_mx,
        edge_index,
        edge_attr,
        node_attr,
        wind_mean,
        wind_std,
        num_nodes,
        input_dim,
        output_dim,
        horizon,
        rnn_units,
        num_layers=1,
        cheb_k=2,
        ycov_dim=5,
        mem_num=16,
        mem_dim=64,
        tau=3,
        interval_hours=3,
        advection_mode="binary_reachability",
        source_weather_mode="daily_repeat",
        advection_weather_mode="persistence",
        decoder_mlp_hidden=0,
        maa_hidden=96,
        source_hidden=64,
        maa_norm="none",
        maa_activation="gelu",
        source_norm="none",
    ):
        super().__init__()
        if advection_mode != "binary_reachability" or (rnn_units, mem_dim, input_dim, ycov_dim) != (
            64,
            64,
            6,
            5,
        ):
            raise ValueError(
                "Expected binary_reachability and the KnowAir 6/5-channel 64-dim configuration"
            )
        self.transport = Transport(
            edge_index, edge_attr, num_nodes, wind_mean, wind_std, tau, interval_hours
        )
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.rnn_units = rnn_units
        self.output_dim = output_dim
        self.horizon = horizon
        self.num_layers = num_layers
        self.cheb_k = cheb_k
        self.ycov_dim = ycov_dim

        self.mem_num = mem_num
        self.mem_dim = mem_dim
        self.glo_memory = self.construct_global_memory()
        self.loc_memory = LocalMemoryModule(self.rnn_units, tau)
        self.maa_hidden = int(maa_hidden)
        self.memory_embed = hidden_mlp(
            2 * self.rnn_units + self.mem_dim,
            self.maa_hidden,
            self.rnn_units,
            maa_norm,
            maa_activation,
        )

        self.encoder = STEncoder(
            self.num_nodes, self.input_dim, self.rnn_units, self.cheb_k, self.num_layers
        )

        self.decoder_dim = self.rnn_units
        self.decoder = STDecoder(
            self.num_nodes, self.rnn_units, self.decoder_dim, self.cheb_k, self.num_layers
        )
        self.field = DelayField(
            num_nodes,
            edge_index,
            edge_attr,
            self.rnn_units,
            self.ycov_dim,
            source_hidden=source_hidden,
            source_norm=source_norm,
        )
        if int(decoder_mlp_hidden) > 0:
            self.proj = nn.Sequential(
                nn.Linear(self.decoder_dim, int(decoder_mlp_hidden)),
                nn.GELU(),
                nn.Linear(int(decoder_mlp_hidden), self.output_dim),
            )
        else:
            self.proj = nn.Linear(self.decoder_dim, self.output_dim)
        self.source_weather_mode = source_weather_mode
        self.advection_weather_mode = advection_weather_mode
        if interval_hours != 3 or not {source_weather_mode, advection_weather_mode} <= {
            "persistence",
            "daily_repeat",
            "weather",
        }:
            raise ValueError("Invalid KnowAir weather mode or interval")

    def weather_inputs(self, x, weather=None):
        if x.size(0) < 8:
            raise ValueError("Need at least 24 hours of 3-hourly history")
        if "weather" in (self.source_weather_mode, self.advection_weather_mode):
            expected = (self.horizon, x.size(1), self.num_nodes, self.ycov_dim)
            if weather is None or weather.shape != expected:
                raise ValueError(f"Expected weather only [H,B,N,5] = {expected}")
            if weather.device != x.device or weather.dtype != x.dtype:
                raise ValueError("Weather must match history dtype and device")
            if not torch.isfinite(weather).all():
                raise ValueError("Nonfinite weather input")

        def select(mode):
            if mode == "weather":
                return weather
            if mode == "persistence":
                return x[-1:, ..., 1:].expand(self.horizon, -1, -1, -1)
            if mode == "daily_repeat":
                return x[-8:, ..., 1:].repeat((self.horizon + 7) // 8, 1, 1, 1)[: self.horizon]
            raise ValueError(f"Unknown weather mode: {mode}")

        return select(self.source_weather_mode), select(self.advection_weather_mode)

    def construct_global_memory(self):
        memory_dict = nn.ParameterDict()
        memory_dict["Memory"] = nn.Parameter(
            torch.randn(self.mem_num, self.mem_dim), requires_grad=True
        )
        memory_dict["Wq"] = nn.Parameter(
            torch.randn(self.rnn_units, self.mem_dim), requires_grad=True
        )
        memory_dict["Wk"] = nn.Parameter(torch.empty(self.mem_dim, self.mem_dim))
        memory_dict["Wv"] = nn.Parameter(torch.empty(self.mem_dim, self.mem_dim))
        memory_dict["We1"] = nn.Parameter(
            torch.randn(self.num_nodes, self.mem_num), requires_grad=True
        )
        memory_dict["We2"] = nn.Parameter(
            torch.randn(self.num_nodes, self.mem_num), requires_grad=True
        )
        for param in memory_dict.values():
            nn.init.xavier_normal_(param)
        return memory_dict

    def global_memory_modeling(self, h_t: torch.Tensor):
        query = torch.matmul(h_t, self.glo_memory["Wq"])
        memory = self.glo_memory["Memory"]
        keys = memory @ self.glo_memory["Wk"]
        values = memory @ self.glo_memory["Wv"]
        att_score = torch.softmax(query @ keys.t(), dim=-1)
        value = att_score @ values
        return value, query

    def initial_history(self, encoded, x):
        lag = self.transport.tau
        T = encoded.size(1) - 1
        if T < 2 * lag:
            raise ValueError("Need at least 2*tau+1 history steps to build all lagged graphs")
        masks = self.transport.reachable(x[T - 2 * lag : T - lag + 1, ..., -2:])
        states = []
        for t, mask in enumerate(masks.unbind(), start=T - lag):
            current = encoded[:, t]
            global_h, _ = self.global_memory_modeling(current)
            local_h = self.loc_memory(
                encoded[:, t - lag + 1 : t + 1], *self.transport.neighbors(mask)
            )
            states.append(self.memory_embed(torch.cat((current, global_h, local_h), -1)))
        return torch.stack(states)

    def forward(self, x, weather=None):
        if x.ndim != 4 or x.shape[2:] != (self.num_nodes, self.input_dim):
            raise ValueError("Expected standardized history [T,B,N,6]")
        batch = x.size(1)
        source_weather, adv_weather = self.weather_inputs(x, weather)
        e1 = self.glo_memory["We1"] @ self.glo_memory["Memory"]
        e2 = self.glo_memory["We2"] @ self.glo_memory["Memory"]
        supports = [F.softmax(F.relu(e1 @ e2.T), dim=-1)]
        encoded, _ = self.encoder(x.transpose(0, 1), self.encoder.init_hidden(batch), supports)
        history = self.initial_history(encoded, x)
        graphs = self.transport(x, adv_weather)[1:]
        operators = self.transport.operator(graphs)
        evolved = solve(
            self.field,
            history,
            operators,
            source_weather,
            self.transport.tau,
            dt=1.0 / (self.horizon + 1),
        )
        previous = history[-1]
        out = []
        for state in evolved:
            decoded, _ = self.decoder(state, [previous] * self.num_layers, supports)
            out.append(self.proj(decoded).squeeze(-1))
            previous = state
        return torch.stack(out)
