"""Discrete-event replay with per-rank dependencies and directed resource arbitration."""
from array import array
from collections import Counter, defaultdict
from math import isclose
from fractions import Fraction
from heapq import heappop, heappush

from ..models.compute_path import LocalDurations
from .collectives import rounds
from .topology import TSP_FRAME_BYTES, TSP_VECTOR_BYTES


class Windows:
    """Shared reservations. Wake blocked actions when a resource regains capacity."""
    def __init__(self, queue):
        self.queue = queue
        self.used = Counter()
        self.peak = Counter()
        self.waiting = defaultdict(list)
        self.returns = {}
        self.serial = 0

    def blocked(self, requests, ready, task):
        for key, limit, size in requests:
            if size > limit:
                raise ValueError(f"Transfer exceeds {key} capacity")
            if self.used[key]+size > limit:
                self.waiting[key].append((ready,task))
                return True
        return False

    def release_at(self, key, size, when):
        self.serial -= 1
        self.returns[self.serial] = key,size
        heappush(self.queue,(when,-1.,self.serial))

    def restore(self, task, when):
        key,size = self.returns.pop(task)
        self.used[key] -= size
        for ready,other in self.waiting.pop(key,()):
            heappush(self.queue,(when,ready,other))


class Tasks:
    def __init__(self):
        self.ops = []
        self.children = []
        self.pending = []
        self.zero_cycles = []
        self.make(())

    def make(self, parents, op=None):
        parents = set(parents)
        if op is None and len(parents) == 1:
            return parents.pop()
        index = len(self.ops)
        self.ops.append(op)
        self.children.append([])
        self.pending.append(len(parents))
        for parent in parents:
            self.children[parent].append(index)
        cycles = max((self.zero_cycles[p] for p in parents), default=0)
        self.zero_cycles.append(cycles + (op[1] if op and op[0] == "compute" else 0))
        return index


class Replay:
    def __init__(self, report, events, fabric, mapping):
        self.report, self.fabric, self.mapping = report, fabric, mapping
        self.events = {e["id"]: e for e in events}
        self.tasks = Tasks()
        self.param = {k: v["value"] for k, v in fabric.config["parameters"].items()}
        self.bw = {k: v["value"] for k, v in fabric.config["bandwidth"].items()}
        self.stats = {}
        self.endpoints = {}
        self.steps = {}
        self.used_forwarders = set()
        hw = report["configuration"]["hardware"]
        hw = hw.get("shared_system", hw)
        self.endpoint_windows = {}
        if fabric.family == "tsp":
            packet = self.param["packet_bytes"]
            ports = 7 if fabric.config["layout"]["local_topology"] == "clique" else 6
            unit_capacity = next(iter(report["profiles"].values()),{}).get("capacity",{}).get("unit_capacity_bytes")
            for chip in report["chips"]:
                size = ports*packet
                if unit_capacity and chip.get("unit_peak_bytes"):
                    headroom = unit_capacity-max(chip["unit_peak_bytes"])
                    size = min(size,max(packet,headroom//2))
                self.endpoint_windows[mapping[chip["chip_id"]]] = size
        self.clock = hw.get("clock_hz") or (hw.get("clock_freq_ghz") or hw.get("clock_ghz") or 0)*1e9
        if fabric.family == "tsp" and self.param["sram_direction_gbps"]:
            bandwidth = self.param["sram_direction_gbps"]
            if hw.get("mem_read_bpc") and hw.get("mem_write_bpc") and self.clock:
                bandwidth = min(bandwidth,min(hw["mem_read_bpc"],hw["mem_write_bpc"])*
                                hw.get("hemispheres",1)*self.clock/1e9)
            # Half the directional memory budget is available for link transfers;
            # the remaining half supports two operand reads per reduction.
            ports = fabric.config["layout"]["local_ports"] + fabric.config["layout"]["external_ports"]
            self.port_rate = bandwidth/(2*ports)
            if self.param["reduce_adds_ns"] is not None:
                self.param["reduce_adds_ns"] = min(self.param["reduce_adds_ns"],bandwidth/16)
        self.missing = [k for k,v in (self.param | self.bw | {"clock_hz": self.clock or None}).items()
                        if v is None]
        if not self.missing and fabric.family != "tsp":
            # Reserve nominal GB/s. The same efficiency factor applies to every
            # link. Exact credits also release cleanly for fractional link rates.
            self.endpoint_limit = Fraction(str(self.param["endpoint_gbps"]))
            self.endpoint_rates = {k: min(Fraction(str(v)), self.endpoint_limit) for k,v in self.bw.items()}
        self._build()

    def _messages(self, event, inputs):
        name = event["id"]
        collect = "deliveries" not in event
        stats = self.stats[name] = Counter(endpoint_tx_bytes=0, hop_payload_bytes=0, int32_adds=0,
                                           transfers=0, rounds=0)
        current = inputs.copy()
        sets = set()
        direct_collective = (event["kind"]=="tp_all_reduce_sum" and self.fabric.family=="tsp"
                             and self.fabric.config["layout"]["local_topology"]=="clique"
                             and len({self.mapping[r]//self.fabric.node_size for r in event["participants"]})==1)
        for ri, transfers in enumerate(rounds(event, self.mapping, self.fabric.node_size, self.fabric)):
            incoming = defaultdict(list)
            for si, (src, dst, size, adds) in enumerate(transfers):
                start = self.mapping[src]
                end = self.mapping[dst]
                local = start//self.fabric.node_size == end//self.fabric.node_size
                sets.add("intra_node" if local else "inter_node")
                stats["endpoint_tx_bytes"] += size
                stats["int32_adds"] += adds
                stats["transfers"] += 1
                stats["rounds"] = ri+1
                # The outer packet is one launch and one endpoint reduction buffer.
                packet_limit = self.param["packet_bytes"]
                if adds and self.fabric.family == "tsp" and packet_limit >= TSP_VECTOR_BYTES:
                    ports = 7 if self.fabric.config["layout"]["local_topology"] == "clique" else 3
                    partial = self.endpoint_windows[end]//ports
                    packet_limit = min(packet_limit,max(1,partial//TSP_VECTOR_BYTES)*TSP_VECTOR_BYTES)
                for offset,length,route in self.fabric.packets(start,end,size,packet_limit,direct=direct_collective):
                    stats["hop_payload_bytes"] += len(route)*length
                    if self.fabric.family == "tsp":
                        frames = (length+TSP_VECTOR_BYTES-1)//TSP_VECTOR_BYTES
                        stats["frame_byte_hops"] += len(route)*frames*TSP_FRAME_BYTES
                    channels = self.fabric.credit_channels(route) if self.fabric.family == "tpu" else ()
                    packet = (name, ri, si, offset, src, dst, length)
                    prev = self.tasks.make([current[src]], ("launch", packet, route[0]))
                    for hi, link in enumerate(route):
                        reduce_here = bool(adds and hi == len(route)-1)
                        parents = [prev, current[dst]] if reduce_here else [prev]
                        prev = self.tasks.make(parents, ("hop", packet, link, hi, len(route), reduce_here, prev,
                                                         channels[hi] if channels else None))
                    if adds:
                        prev = self.tasks.make([prev], ("add", packet))
                    incoming[dst].append(prev)
            for dst, arrivals in incoming.items():
                if collect:
                    arrivals.append(current[dst])
                current[dst] = self.tasks.make(arrivals)
        if stats["int32_adds"] != event.get("int32_adds", 0):
            raise ValueError(f"INT32 conservation failed at {name}")
        stats["route_class"] = next(iter(sets)) if len(sets) == 1 else ("mixed" if sets else "local")
        return current

    def _build(self):
        r = self.report
        local = LocalDurations(r["chips"], r["stages"], r["profiles"])
        free = dict.fromkeys(local.inventory, 0)
        finished, last = {}, {}
        for node in r["schedule"]:
            name = node["id"]
            deps = node["depends_on"]
            def ready(chip):
                return self.tasks.make(finished[d].get(chip, last[d]) for d in deps) if deps else 0
            event = self.events.get(name)
            if "profile_node" in node:
                outputs = {}
                for chip, _, operator in local.rank_operators(node):
                    duration = operator["local_compute_cycles"]
                    outputs[chip] = self.tasks.make([ready(chip), free[chip]], ("compute", duration, self.mapping[chip], operator))
                    if duration:
                        free[chip] = outputs[chip]
                if event:
                    transmitted = self._messages(event, outputs)
                    outputs = {c: transmitted[c] for c in event.get("destinations", outputs)}
            elif node.get("operation") == "input" and deps:
                outputs = dict.fromkeys(node["chips"], self.tasks.make(last[d] for d in deps))
            elif event:
                inputs = {c: ready(c) for c in event["participants"]}
                transmitted = self._messages(event, inputs)
                outputs = {c: ready(c) for c in node.get("chips", [])}
                for d in event["deliveries"]:
                    outputs[d["destination"]] = transmitted[d["destination"]]
            else:
                outputs = {c: ready(c) for c in node.get("chips", [node.get("owner_chip")])}
            finished[name] = outputs
            last[name] = self.tasks.make(outputs.values())
            if event:
                self.endpoints[name] = outputs
            if name.startswith("step."):
                step = int(name.split("/",1)[0][5:])
                self.steps[step] = last[name]
        self.final = last[r["schedule"][-1]["id"]]
        self.steps[max(self.steps)] = self.final
        zero = self.tasks.zero_cycles[self.final]
        if zero != r["critical_path_cycles"]:
            raise ValueError(f"Zero-network replay {zero} differs from compute report {r['critical_path_cycles']}")

    def _critical_path_parts(self, parent, released, started, finish):
        """Follow the latest dependency at each join; charge queueing at the blocked event.

        A cut-through child may start at first-flit arrival. Only the upstream
        prefix before that release belongs to this chain.
        """
        parts = Counter()
        task = self.final
        end = finish
        while task >= 0:
            op = self.tasks.ops[task]
            start = started[task]
            wait = max(0., min(end, start) - released[task])
            duration = max(0., end - start)
            if op and op[0] == "compute":
                operator = op[3]
                if op[1]:
                    group = operator.get("operator_group", "other")
                    arithmetic = operator["arithmetic_cycles"] * 1e9/self.clock
                    control = operator["control_cycles"] * 1e9/self.clock
                    parts["compute/" + group] += arithmetic
                    parts["control/" + group] += control
                    parts["memory/" + group] += max(0., duration - arithmetic - control)
                parts["network/shared_port_wait"] += wait
            elif op:
                kind = self.events[op[1][0]]["kind"]
                parts["network/" + kind] += wait + duration
            end = released[task]
            task = parent[task]
        if not isclose(sum(parts.values()), finish, rel_tol=1e-9, abs_tol=1e-5):
            raise ValueError("Critical-path partition differs from simulated wall time")
        return dict(parts)

    def run(self, write, *, breakdown=False):
        tasks = self.tasks
        times = [0.] * len(tasks.ops)
        if breakdown:
            parent = array("i", [-1]) * len(tasks.ops)
            released = array("d", [0.]) * len(tasks.ops)
            started = array("d", [0.]) * len(tasks.ops)
        queue = []
        forwarding_intervals = defaultdict(list)
        tsp = self.fabric.family == "tsp"
        ici = self.fabric.family == "tpu"
        vector_bytes = TSP_VECTOR_BYTES if tsp else self.param.get("ici_fragment_bytes",0)
        windows = Windows(queue)
        compute_until, network_until = defaultdict(float), defaultdict(float)
        # Per-hop start, first-vector arrival, and penultimate-vector arrival.
        # Keeping trains compressed avoids one DAG entry per vector on every hop.
        trains = {}
        for i,n in enumerate(tasks.pending):
            if n == 0:
                heappush(queue, (0., 0., i))
        free = defaultdict(float)
        traffic = defaultdict(Counter)
        serviced = 0
        # If calibration is incomplete the same dependency graph emits bytes/actions
        # with null times. Do not publish the ordering as a timing estimate.
        timed = not self.missing
        while queue:
            when, ready, i = heappop(queue)
            if i < 0:
                windows.restore(i,when)
                continue
            op = tasks.ops[i]
            finish = when
            if op and op[0] == "compute":
                if tsp and timed and op[1] and network_until[op[2]] > when:
                    heappush(queue,(network_until[op[2]],ready,i))
                    continue
                finish += op[1]*1e9/self.clock if timed else 0
                if tsp and op[1]:
                    compute_until[op[2]] = finish
            elif op:
                kind, packet = op[:2]
                name, ri, si, offset, src, dst, size = packet
                start, end = self.mapping[src], self.mapping[dst]
                resources = []
                requests = []
                endpoint_rates = []
                duration, flight = 0., 0.
                if kind == "launch":
                    resources = [f"launch:{op[2]}" if tsp else f"launch:{start}"]
                    duration = self.param["startup_ns"] if timed else 0.
                elif kind == "add":
                    resources = [f"reduce:{end}"]
                    duration = size/4/self.param["reduce_adds_ns"] if timed else 0.
                else:
                    link, hi, hops, reduce_here, upstream, credit = op[2:]
                    a,b,medium,pool,_ = self.fabric.links[link//2]
                    if link%2:
                        a,b = b,a
                    resources = [f"link:{link}"]
                    if pool:
                        resources.append(pool)
                    tx = f"tx:{start}:{link}"
                    rx = f"rx:{end}:{link}"
                    # TSP DMA reads/writes resident tensors as vectors. Accumulation
                    # needs the incoming stripe until the scheduled add completes.
                    tx_bytes = min(size,TSP_VECTOR_BYTES) if tsp else size
                    rx_bytes = size if reduce_here else tx_bytes
                    if hi == 0:
                        resources.append(tx)
                        requests.append((f"tx_buffer:{start}",self.endpoint_windows.get(start,self.param["packet_bytes"]),tx_bytes))
                    if hi == hops-1:
                        resources.append(rx)
                        requests.append((f"rx_buffer:{end}",self.endpoint_windows.get(end,self.param["packet_bytes"]),rx_bytes))
                    if timed and not tsp:
                        rate = self.endpoint_rates[medium]
                        if hi == 0:
                            endpoint_rates.append((f"tx_rate:{start}", self.endpoint_limit, rate))
                        if hi == hops-1:
                            endpoint_rates.append((f"rx_rate:{end}", self.endpoint_limit, rate))
                        requests.extend(endpoint_rates)
                    if credit:
                        requests.append((credit,self.param["credit_window_bytes"],size))
                    if hi > 0:
                        self.used_forwarders.add(a)
                    if timed:
                        rate = self.bw[medium]
                        if hi == 0 or hi == hops-1:
                            rate = min(rate, self.param["endpoint_gbps"])
                        if tsp:
                            rate = min(rate,self.port_rate)
                        rate *= self.param["efficiency"]
                        wire_payload = ((size+vector_bytes-1)//vector_bytes)*vector_bytes if tsp else size
                        serialization = duration = wire_payload / rate
                        flight = self.param.get(f"{medium}_flight_ns", self.param["flight_ns"])
                        if vector_bytes:
                            first_arrival = when + min(wire_payload, vector_bytes) / rate + flight
                            tail = (wire_payload - 1) % vector_bytes + 1
                            before_tail = when + (wire_payload - tail) / rate
                            if hi and wire_payload > vector_bytes:
                                # Across equal-sized vectors the last completion is
                                # limited by the local link or the last arriving
                                # input vector. Handle the short tail separately.
                                before_tail = max(before_tail, trains[upstream][2] + vector_bytes / rate)
                                duration = max(before_tail, times[upstream]) - when + tail / rate
                available = max(free[res] for res in resources)
                if tsp and timed and kind == "hop":
                    available = max(available,compute_until[a],compute_until[b])
                if tsp and timed and kind == "add":
                    available = max(available,compute_until[end])
                if available > when:
                    heappush(queue, (available, ready, i))
                    continue
                if timed and windows.blocked(requests,ready,i):
                    continue
                if timed:
                    for key,_,amount in requests:
                        windows.used[key] += amount
                        windows.peak[key] = max(windows.peak[key],windows.used[key])
                finish = when+duration+flight
                for res in resources:
                    free[res] = when+duration
                    row = traffic[res]
                    row["busy_ns"] += duration
                    row["wait_ns"] += when-times[i]
                    if kind == "hop":
                        row["payload_bytes"] += size
                if kind == "add" and timed:
                    windows.release_at(f"rx_buffer:{end}",size,finish)
                    if tsp:
                        network_until[end] = max(network_until[end],finish)
                if kind == "hop" and timed:
                    for key, _, rate in endpoint_rates:
                        windows.release_at(key, rate, when+duration)
                    if tsp:
                        network_until[a] = max(network_until[a],when+duration)
                        network_until[b] = max(network_until[b],finish)
                    if hi == 0:
                        windows.release_at(f"tx_buffer:{start}",tx_bytes,when+duration)
                    if hi == hops-1 and not reduce_here:
                        windows.release_at(f"rx_buffer:{end}",rx_bytes,finish)
                    if credit and hi:
                        windows.release_at(tasks.ops[upstream][7],size,when+duration+flight)
                    if credit and hi == hops-1:
                        windows.release_at(credit,size,finish+flight)
                row = dict(record_type="action", event_id=name, round=ri, send=si, offset=offset,
                           src_rank=src, dst_rank=dst, bytes=size, action=kind,
                           start_ns=when if timed else None, finish_ns=finish if timed else None,
                           wait_ns=when-times[i] if timed else None)
                if kind == "hop":
                    if hi > 0 and timed:
                        reserve = trains.pop(upstream)[0] if vector_bytes else times[upstream]
                        forwarding_intervals[a].extend(((reserve, size), (when+duration, -size)))
                    if timed and vector_bytes and hi < hops-1:
                        trains[i] = (when, first_arrival, before_tail + flight)
                    row.update(link=link, hop=hi, from_slot=a, to_slot=b, medium=medium, shared_pool=pool,
                               serialization_ns=serialization if timed else None, last_hop=hi==hops-1,
                               reduction_receive=reduce_here,
                               rx_scratch_release_ns=finish if timed and hi==hops-1 and not reduce_here else None)
                    if vector_bytes:
                        row.update(first_vector_arrival_ns=first_arrival if timed else None,
                                   reservation_ns=duration if timed else None)
                    if tsp:
                        row.update(frame_bytes=((size+TSP_VECTOR_BYTES-1)//TSP_VECTOR_BYTES)*TSP_FRAME_BYTES)
                    if ici:
                        row.update(credit_channel=credit, credit_release_ns=(finish+flight
                                   if timed and hi==hops-1 else None))
                elif kind == "add":
                    row.update(int32_adds=size//4, operand_read_bytes=2*size, result_write_bytes=size,
                               rx_scratch_release_ns=finish if timed else None, to_slot=end)
                write(row)
            if breakdown:
                started[i] = when
            times[i] = finish
            serviced += 1
            for j in tasks.children[i]:
                release = finish
                child = tasks.ops[j]
                if timed and vector_bytes and child and child[0] == "hop" and child[3] > 0 and child[6] == i:
                    release = trains[i][1]
                if breakdown and (release > times[j] or parent[j] < 0):
                    parent[j], released[j] = i, release
                times[j] = max(times[j], release)
                tasks.pending[j] -= 1
                if tasks.pending[j] == 0:
                    heappush(queue, (times[j],times[j],j))
        if serviced != len(times) or any(windows.used.values()):
            raise ValueError(f"Incomplete DAG or outstanding buffer credits: {serviced}/{len(times)}")
        totals = Counter()
        for name, stats in self.stats.items():
            e = self.events[name]
            rank_ns = {c: times[t] if timed else None for c,t in self.endpoints[name].items()}
            write(dict(record_type="event", event_id=name, kind=e["kind"], dtype=e["dtype"],
                       participants=e["participants"], logical_tensor_bytes=e["logical_tensor_bytes"],
                       destination_ready_ns=rank_ns, finish_ns=max(rank_ns.values()) if timed else None,
                       wire_bytes=None, **stats))
            totals.update({k:v for k,v in stats.items() if isinstance(v,int)})
        if not timed:
            for row in traffic.values():
                row["busy_ns"] = row["wait_ns"] = None
        steps = []
        prev = zero_prev = 0
        for step,t in sorted(self.steps.items()):
            end, zero = times[t], tasks.zero_cycles[t]
            steps.append(dict(step=step, compute_cycles=zero-zero_prev, end_ns=end if timed else None,
                              system_ns=end-prev if timed else None))
            prev, zero_prev = end, zero
        fifo_peaks = {}
        for device, changes in forwarding_intervals.items():
            live = peak = 0
            for _, delta in sorted(changes):
                live += delta
                peak = max(peak, live)
            fifo_peaks[device] = peak
        extra = {"critical_path_ns": self._critical_path_parts(parent, released, started, times[self.final])} if timed and breakdown else {}
        return dict(**extra, system_ns=times[self.final] if timed else None, clock_hz=self.clock or None,
                    zero_network_cycles=tasks.zero_cycles[self.final], steps=steps, totals=dict(totals),
                    resources=dict(traffic), timing_status="missing_parameters" if not timed else "assumed",
                    missing_parameters=self.missing, forwarding_devices=sorted(self.used_forwarders),
                    forwarding_fifo_peak_bytes=fifo_peaks if timed else None,
                    frame_byte_hops=(totals["frame_byte_hops"] if tsp else None),
                    endpoint_window_limits=self.endpoint_windows if tsp else None,
                    endpoint_buffer_peaks=({k:v for k,v in windows.peak.items() if "_buffer:" in k} if timed else None),
                    schedule_policy=("offline deterministic port reservations; native compute excludes C2C SRAM service"
                                     if tsp else "credit-limited dimension-order ICI" if ici
                                     else "HGX NVSwitch and NDR InfiniBand" if self.fabric.family == "gpu"
                                     else "direct NPU RoCE"),
                    forwarding_storage=("local TSP SRAM; reserve valid bytes of each launch from incoming hop start "
                                        "through outgoing serialization; per-slot peak is a conservative bound"
                                        if tsp else "finite per-directed-VC ICI credit window" if ici else
                                        "dedicated fabric SRAM, unbounded in center scenario; observed peak per device"),
                    wire_bytes=None, wire_bytes_reason=("C2C frames reported in frame_byte_hops; PHY/FEC excluded"
                                                       if tsp else "Protocol encoding, framing and padding uncalibrated"))
