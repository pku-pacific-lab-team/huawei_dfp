"""Deterministic physical wiring. A cable has one resource per direction."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, isfinite, prod
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "system"
CONFIGS = {"ascend": "ascend910_hccs", "tpu": "tpu_v4_ici", "tsp": "tsp_dragonfly",
           "cim_tsp": "tsp_dragonfly", "h100": "h100_nvlink_ib", "a100": "a100_nvlink_ib"}

# Groq ISCA 2022, Fig. 11. Also used for older external TSP configuration files.
TSP_VECTOR_BYTES = 320
TSP_FRAME_BYTES = 328


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(arch, folder=CONFIG_DIR):
    config = json.loads((folder / (CONFIGS[arch] + ".json")).read_bytes())
    expected_family = "tsp" if arch == "cim_tsp" else "gpu" if arch in ("h100", "a100") else arch
    if config["family"] != expected_family:
        raise ValueError("Fabric family does not match architecture")
    # Old external configuration files inherit new mechanisms, preserving their
    # explicitly supplied timing parameters and topology settings.
    if folder != CONFIG_DIR:
        base = load_config(arch)
        config["layout"] = base["layout"] | config["layout"]
        config["parameters"] = base["parameters"] | config["parameters"]
    if config["family"] == "tsp":
        forwarding = config.setdefault("forwarding", dict(vector_payload_bytes=TSP_VECTOR_BYTES))
        if forwarding["vector_payload_bytes"] != TSP_VECTOR_BYTES:
            raise ValueError("TSP forwarding requires 320-byte vectors")
    parameter_units = {
        "efficiency": "fraction", "startup_ns": "ns", "flight_ns": "ns",
        "endpoint_gbps": "GB/s", "reduce_adds_ns": "INT32 adds/ns", "packet_bytes": "B",
        "ici_fragment_bytes": "B", "credit_window_bytes": "B",
        "sram_direction_gbps": "GB/s",
    }
    for key, param in (config["parameters"] | config["bandwidth"]).items():
        if key in config["bandwidth"]:
            unit = "GB/s"
        elif key.endswith("_flight_ns") and key[:-10] in config["bandwidth"]:
            unit = "ns"
        else:
            unit = parameter_units.get(key)
        if unit is None or not isinstance(param, dict) or param.get("unit") != unit:
            raise ValueError(f"Invalid fabric parameter or unit for {key}")
        v = param["value"]
        if v is not None and (type(v) not in (float, int) or not isfinite(v) or v < 0 or
                              (v == 0 and key not in ("flight_ns", "startup_ns") and not key.endswith("_flight_ns"))):
            raise ValueError(f"Invalid fabric parameter {key}")
    p = config["parameters"]
    if p["efficiency"]["value"] is not None and p["efficiency"]["value"] > 1:
        raise ValueError("Payload efficiency must be at most one")
    packet = p["packet_bytes"]["value"]
    if type(packet) is not int or packet < 4 or packet % 4:
        raise ValueError("Packet size must be an integral number of INT32 words")
    if config["family"] == "tpu":
        fragment = p["ici_fragment_bytes"]["value"]
        if fragment is not None and (type(fragment) is not int or fragment < 1):
            raise ValueError("ICI forwarding fragment must be a positive integer")
        window = p["credit_window_bytes"]["value"]
        if window is not None and (type(window) is not int or window < packet):
            raise ValueError("ICI credit window must hold at least one packet")
    return config


class Fabric:
    def __init__(self, config, required_slots, physical_slots=0):
        if required_slots < 1:
            raise ValueError("A fabric needs an occupied slot")
        self.config = config
        self.family = config["family"]
        self.links = []
        self.adj = defaultdict(list)
        self._routes = {}
        self._alternatives = {}
        self.spares = set()
        self.ici_edges = {}
        self.roce_edges = {}
        self.nvlink_edges = {}
        self.ib_edges = {}
        self._channels = {}
        self.ports = set()
        layout = config["layout"]
        self.shape = None
        if self.family == "tsp":
            self._dragonfly(required_slots, layout, physical_slots)
        elif self.family == "ascend":
            self._ascend(max(required_slots, physical_slots), layout)
        elif self.family == "gpu":
            self._gpu(max(required_slots, physical_slots), layout)
        else:
            self._tpu(max(required_slots, physical_slots), layout)
        for neighbours in self.adj.values():
            neighbours.sort(key=lambda item: item[1])
        visited, todo = {0}, [0]
        while todo:
            for other, _ in self.adj[todo.pop()]:
                if other not in visited:
                    visited.add(other)
                    todo.append(other)
        if not set(range(self.slots)).issubset(visited):
            raise ValueError("Disconnected physical fabric")

    def _connect(self, a, b, kind, pool=None, ports=None):
        if a == b:
            raise ValueError("Self cable")
        if ports is not None:
            for device, port in zip((a, b), ports):
                if (device, port) in self.ports:
                    raise ValueError(f"Duplicate physical port {device}/{port}")
                self.ports.add((device, port))
        i = len(self.links)
        self.links.append((a, b, kind, pool, ports))
        self.adj[a].append((b, 2*i))
        self.adj[b].append((a, 2*i+1))
        if kind == "roce":
            self.roce_edges[a,b] = 2*i
            self.roce_edges[b,a] = 2*i+1
        elif kind == "nvlink":
            self.nvlink_edges[a,b] = 2*i
            self.nvlink_edges[b,a] = 2*i+1
        elif kind == "ib":
            self.ib_edges[a,b] = 2*i
            self.ib_edges[b,a] = 2*i+1

    def _dragonfly(self, count, cfg, physical_slots):
        slots, nodes = cfg["slots_per_node"], cfg["nodes_per_rack"]
        live = nodes - cfg["spare_nodes_per_rack"]
        if not 0 < live <= nodes or cfg["local_topology"] not in ("clique", "ring3"):
            raise ValueError("Invalid TSP local topology or spare count")
        racks = max(ceil(count / (live * slots)), ceil(physical_slots / (nodes * slots)))
        self.slots = racks * nodes * slots
        self.node_size = slots
        external = [0] * (racks * nodes)
        def port(node):
            index = external[node]
            if index >= slots * cfg["external_ports"]:
                raise ValueError(f"External port budget exhausted on node {node}")
            external[node] += 1
            return node * slots + index % slots, cfg["local_ports"] + index // slots
        def join(a, b, kind):
            x, xp = port(a)
            y, yp = port(b)
            self._connect(x, y, kind, ports=(xp, yp))
        if cfg["local_ports"] < slots - 1:
            raise ValueError("Insufficient local ports for a complete node")
        for n in range(racks * nodes):
            if n % nodes >= live:
                self.spares.update(range(n*slots,(n+1)*slots))
            if cfg["local_topology"] == "clique":
                for a, b in combinations(range(slots), 2):
                    self._connect(n*slots+a, n*slots+b, "local", ports=(b-1, a))
            else:
                for a in range(slots):
                    for lane in range(3):
                        self._connect(n*slots+a, n*slots+(a+1)%slots, "local", ports=(lane, 3+lane))
        for rack in range(racks):
            for a, b in combinations(range(rack*nodes, (rack+1)*nodes), 2):
                for _ in range(cfg["parallel_node_links"]):
                    join(a, b, "node")
        cursor = [0] * racks
        remaining = slots*cfg["external_ports"] - (nodes-1)*cfg["parallel_node_links"]
        multiplicity = live*remaining // max(1,racks-1)
        if racks > 1 and multiplicity < 1:
            raise ValueError("Insufficient live external port budget to connect rack pairs")
        for lane in range(multiplicity if racks > 1 else 0):
            for a, b in combinations(range(racks), 2):
                join(a*nodes+cursor[a] % live, b*nodes+cursor[b] % live, "rack")
                cursor[a] += 1
                cursor[b] += 1
        self.order = [s for s in range(self.slots) if s not in self.spares]

    def _ascend(self, count, cfg):
        group, server = cfg["group_size"], cfg["server_size"]
        self.node_size = group
        self.slots = ceil(count/server)*server
        self.order = range(self.slots)
        servers = self.slots // server
        for s in range(servers):
            for a, b in combinations(range(s*server, (s+1)*server), 2):
                if a//group != b//group:
                    self._connect(a, b, "pcie", f"pcie:{s}")
            for g in range(s*server, (s+1)*server, group):
                for a, b in combinations(range(g, g+group), 2):
                    self._connect(a, b, "hccs")
            leaf = -1-s//cfg["servers_per_leaf"]
            for a in range(s*server,(s+1)*server):
                self._connect(a, leaf, "roce")
        leaves = ceil(servers / cfg["servers_per_leaf"])
        if leaves > 1:
            for l in range(leaves):
                for spine in range(cfg["spines"]):
                    self._connect(-1-l, -1-leaves-spine, "roce")

    def _gpu(self, count, cfg):
        server = cfg["server_size"]
        self.node_size = server
        self.slots = ceil(count / server) * server
        self.order = range(self.slots)
        servers = self.slots // server
        leaves = ceil(servers / cfg["servers_per_leaf"])
        for s in range(servers):
            nvswitch = -1 - s
            leaf = -1 - servers - s // cfg["servers_per_leaf"]
            for a in range(s * server, (s + 1) * server):
                self._connect(a, nvswitch, "nvlink")
                self._connect(a, leaf, "ib")
        if leaves > 1:
            for l in range(leaves):
                for spine in range(cfg["spines"]):
                    self._connect(-1 - servers - l, -1 - servers - leaves - spine, "ib")

    def _tpu(self, count, cfg):
        self.node_size = 1
        pod_chips = cfg.get("pod_chips", 4096)  # Older reports predate the explicit pod limit.
        if count > pod_chips:
            raise ValueError("TPU placement exceeds the ICI domain of one pod")
        shapes = [*cfg["mesh_shapes"], cfg["cube"]]
        if any(len(s) != 3 or any(type(n) is not int or n <= 0 for n in s) for s in shapes):
            raise ValueError("TPU slice dimensions must be three positive integers")
        shape = next((s for s in cfg["mesh_shapes"] if prod(s) >= count), None)
        self.torus = torus = shape is None
        if torus:
            shape = list(cfg["cube"])
            while prod(shape) < count:
                shape[shape.index(min(shape))] *= 2
        x, y, z = self.shape = shape
        self.slots = prod(shape)
        if self.slots > pod_chips:
            raise ValueError("TPU slice exceeds the ICI domain of one pod")
        def idx(a, b, c):
            return (c*y+b)*x+a
        plane = [idx(a,b,0) for b in range(y) for a in
                 (range(x) if b % 2 == 0 else reversed(range(x)))]
        self.order = [c*x*y+i for c in range(z) for i in (plane if c%2 == 0 else reversed(plane))]
        for point in product(range(x), range(y), range(z)):
            for axis, length in enumerate(shape):
                dest = list(point)
                dest[axis] = (dest[axis]+1) % length
                if length > 1 and (point[axis]+1 < length or torus):
                    link = 2*len(self.links)
                    self.ici_edges[idx(*point),axis,1] = link
                    self.ici_edges[idx(*dest),axis,-1] = link+1
                    self._connect(idx(*point), idx(*dest), "ici")

    def coords(self, slot):
        x,y,_ = self.shape
        return (slot%x,slot//x%y,slot//(x*y))

    def _dor(self, src, dst):
        point, target, result = list(self.coords(src)), self.coords(dst), []
        for axis in sorted(range(3), key=lambda i:-self.shape[i]):
            length = self.shape[axis]
            delta = target[axis]-point[axis]
            if not delta:
                continue
            if self.torus:
                forward = delta % length
                delta = forward if (2*forward < length or
                    (2*forward == length and point[axis]%2 == 0)) else forward-length
            sign = 1 if delta > 0 else -1
            for _ in range(abs(delta)):
                result.append(self.ici_edges[src,axis,sign])
                point[axis] = (point[axis]+sign)%length
                src = (point[2]*self.shape[1]+point[1])*self.shape[0]+point[0]
        return tuple(result)

    def route(self, src, dst):
        if src == dst:
            return ()
        key = src, dst
        if key in self._routes:
            return self._routes[key]
        if self.family == "ascend" and src//self.config["layout"]["server_size"] != dst//self.config["layout"]["server_size"]:
            cfg = self.config["layout"]
            per_leaf = cfg["server_size"]*cfg["servers_per_leaf"]
            left, right = -1-src//per_leaf,-1-dst//per_leaf
            middle = [left]
            if left != right:
                spine = -1-ceil(self.slots/per_leaf)-(src+dst)%cfg["spines"]
                middle.extend((spine,right))
            endpoints = [src,*middle,dst]
            path = tuple(self.roce_edges[a,b] for a,b in zip(endpoints,endpoints[1:]))
        elif self.family == "gpu":
            cfg = self.config["layout"]
            server = cfg["server_size"]
            if src // server == dst // server:
                nvswitch = -1 - src // server
                path = (self.nvlink_edges[src, nvswitch], self.nvlink_edges[nvswitch, dst])
            else:
                servers = self.slots // server
                per_leaf = server * cfg["servers_per_leaf"]
                left = -1 - servers - src // per_leaf
                right = -1 - servers - dst // per_leaf
                middle = [left]
                if left != right:
                    leaves = ceil(servers / cfg["servers_per_leaf"])
                    spine = -1 - servers - leaves - (src + dst) % cfg["spines"]
                    middle.extend((spine, right))
                endpoints = [src, *middle, dst]
                path = tuple(self.ib_edges[a, b] for a, b in zip(endpoints, endpoints[1:]))
        elif self.family == "tpu":
            path = self._dor(src,dst)
        else:
            path = self._shortest(src,dst)
        if not path:
            raise ValueError(f"No route from {src} to {dst}")
        self._routes[key] = path
        return path

    def _shortest(self, src, dst, forbidden=()):
        # Bidirectional breadth-first search, expanding one entire depth at a time.
        boundary = None
        if self.family == "tsp":
            for group in (self.node_size,self.node_size*self.config["layout"]["nodes_per_rack"]):
                if src//group == dst//group:
                    boundary = group
                    break
        left, right = {src: None}, {dst: None}
        lf, rf = [src], [dst]
        while lf and rf:
            forward = len(lf) <= len(rf)
            front, seen, opposite = (lf, left, right) if forward else (rf, right, left)
            following = []
            for here in front:
                for there, link in self.adj[here]:
                    if (there in seen or there in self.spares or link//2 in forbidden or
                            (boundary and there//boundary != src//boundary)):
                        continue
                    seen[there] = here, link if forward else link ^ 1
                    if there in opposite:
                        path = []
                        cur = there
                        while left[cur]:
                            cur, edge = left[cur]
                            path.append(edge)
                        path.reverse()
                        cur = there
                        while right[cur]:
                            cur, edge = right[cur]
                            path.append(edge)
                        return tuple(path)
                    following.append(there)
            if forward:
                lf = following
            else:
                rf = following
        return ()

    def stripes(self, src, dst, size):
        """Static, edge-disjoint TSP lanes; preserve contiguous, word-aligned tensor offsets."""
        first = self.route(src,dst)
        if self.family != "tsp" or size <= 8192:
            return [(0,size,first)]
        lanes = min(3,ceil(size/8192))
        key = (src,dst,lanes)
        if key not in self._alternatives:
            paths = [first]
            occupied = {e//2 for e in first}
            for _ in range(1,lanes):
                path = self._shortest(src,dst,occupied)
                if not path or len(path) > len(first)+1:
                    break
                paths.append(path)
                occupied.update(e//2 for e in path)
            self._alternatives[key] = paths
        paths = self._alternatives[key]
        vectors = ceil(size/TSP_VECTOR_BYTES)
        result = []
        for i,path in enumerate(paths):
            lo = (vectors*i//len(paths))*TSP_VECTOR_BYTES
            hi = min(size,(vectors*(i+1)//len(paths))*TSP_VECTOR_BYTES)
            result.append((lo,hi,path))
        return result

    def describe(self):
        return dict(family=self.family, installed_slots=self.slots, shape=self.shape,
                    cables=len(self.links), occupied_explicit_ports=len(self.ports),
                    switches=sum(v < 0 for v in self.adj), topology_hash=digest(self.links),
                    wiring_version=2, hot_spare_slots=len(self.spares),
                    link_id="2*cable_index + direction (0 forward, 1 reverse)",
                    rack_cut_GBps_per_direction=(sum(e[2] == "rack" and
                    (e[0] < self.node_size*self.config["layout"]["nodes_per_rack"]) for e in self.links) *
                    self.config["bandwidth"]["rack"]["value"] if self.family == "tsp" and
                    self.config["bandwidth"]["rack"]["value"] is not None else None))

    def packets(self, start, end, size, packet_bytes, *, direct=False):
        stripes = [(0,size,self.route(start,end))] if direct else self.stripes(start,end,size)
        for lo, hi, route in stripes:
            for offset in range(lo, hi, packet_bytes):
                yield offset, min(packet_bytes,hi-offset), route

    def credit_channels(self, route):
        """Dateline virtual channels for a regular torus; meshes need one per link."""
        if route in self._channels:
            return self._channels[route]
        channels = []
        previous_axis, channel = None, 0
        for edge in route:
            a,b = self.links[edge//2][:2]
            before, after = self.coords(a), self.coords(b)
            axis = next(i for i in range(3) if before[i] != after[i])
            if axis != previous_axis:
                previous_axis, channel = axis, 0
            if self.torus and after[axis] < before[axis]:
                channel = 1
            channels.append(f"ici_credit:{edge}:{channel}")
        self._channels[route] = tuple(channels)
        return self._channels[route]
