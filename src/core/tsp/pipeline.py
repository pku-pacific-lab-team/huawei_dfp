"""Head issue, one pending LW, and in-order local MEM writeback."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil


def row_windows(tile, caps):
    """Build a repeated row schedule. Increase II if two phases alias a port."""
    transfers = [(offset, duration, {k: Fraction(n, duration) for k, n in amounts.items()})
                 for offset, duration, amounts in tile["row_transfers"]]
    ii = tile["row_interval_cycles"]
    while True:
        changes = defaultdict(Counter)
        for row in range(tile["rows"]):
            for offset, duration, rates in transfers:
                at = row * ii + offset
                changes[at].update(rates)
                changes[at + duration].subtract(rates)
        active = Counter()
        windows = []
        previous = None
        for at in sorted(changes):
            if previous is not None and previous < at and active:
                windows.append((previous, at, dict(active)))
            active.update(changes[at])
            active = +active
            if any(rate > caps[key] for key, rate in active.items()):
                break
            previous = at
        else:
            return ii, windows
        if tile["rows"] == 1:
            raise ValueError("A single TSP row exceeds a port capacity")
        ii += 1


def earliest_start(start, windows, outstanding, caps):
    """Shift the new row train until all overlapping reservations fit."""
    while True:
        later = start
        for old_start, old_end, old in outstanding:
            for left, right, new in windows:
                if start + left >= old_end:
                    break
                if start + right > old_start and any(
                        old.get(k, 0) + rate > caps[k] for k, rate in new.items()):
                    later = max(later, old_end - left)
        if later == start:
            return start
        start = later


def schedule_prefetch(tiles, capacities, propagation, buffer_bytes):
    caps = {key: Fraction(str(value)) for key, value in capacities.items()}
    peaks = dict.fromkeys(caps, Fraction(0))
    weight_changes = [i for i, tile in enumerate(tiles) if tile["weight_bytes"]]
    pending = None
    change_index = 0
    now = stall = install = rows = load_cycles = overlap = 0
    output_wait = last_write = 0
    output_writes = {}
    timeline, segments = [], []
    loads = {}

    outstanding = []
    next_acc = 0
    shapes = {}

    def load_piece(start, duration, available, background, row_rates):
        nonlocal load_cycles, overlap
        if pending is None or not pending["remaining"]:
            return start
        tile = tiles[pending["index"]]
        # Payload and vector-padded stream traffic must make equal progress.
        demand = {"mem_read": tile["weight_bytes"],
                  "stream_to_mxm": tile["weight_stream_bytes"]}
        rate = min(available[key] / size for key, size in demand.items())
        if rate <= 0:
            return start
        cycles = ceil(pending["remaining"] / rate)
        if duration is not None:
            cycles = min(cycles, duration)
        if not cycles:
            return start
        amount = min(pending["remaining"], rate * cycles)
        rates = {key: size * amount / cycles for key, size in demand.items()}
        for key, value in rates.items():
            peaks[key] = max(peaks[key], value + (row_rates or {}).get(key, 0))
        entry = loads.setdefault(pending["index"], {"start": start, "end": start})
        entry["end"] = start + cycles
        segments.append({"tile_index": pending["index"], "start": start, "end": start + cycles,
                         "overlaps_rows": background,
                         "payload_bytes": float(demand["mem_read"] * amount),
                         "stream_bytes": float(demand["stream_to_mxm"] * amount),
                         "rates_bpc": {key: float(value) for key, value in rates.items()}})
        pending["remaining"] -= amount
        load_cycles += cycles
        overlap += cycles if background else 0
        return start + cycles

    def load_window(start, stop, background):
        if pending is None or not pending["remaining"]:
            return start
        at = start
        for left, right, row_rates in outstanding:
            if right <= at:
                continue
            if stop is not None and left >= stop:
                break
            if at < left:
                at = load_piece(at, left-at, caps, background, {})
                if pending is None or not pending["remaining"]:
                    return at
            end = right if stop is None else min(right, stop)
            available = {key: cap - row_rates.get(key, 0) for key, cap in caps.items()}
            loaded = load_piece(at, end-at, available, background, row_rates)
            if pending is None or not pending["remaining"]:
                return loaded
            at = end
        return load_piece(at, None if stop is None else max(0, stop-at), caps, background, {})

    for index, tile in enumerate(tiles):
        changed = tile["weight_bytes"]
        arrival = now
        if changed:
            if changed > buffer_bytes:
                raise ValueError("unsupported_capacity: pending TSP weights exceed weight_buffer_bytes")
            if pending is None:
                pending = {"index": index, "remaining": Fraction(1)}
            assert pending["index"] == index
            now = load_window(now, None, False)
            assert not pending["remaining"]
            stall += now - arrival
            # LW has populated the inactive banks. IW_BUFFER only changes their selectors.
            install_start = now
            # Each lane sees the same ordered IW/ACC/LW waves, one hop apart.
            now += 1
            install += 1
            pending = None
            change_index += 1
        else:
            install_start = now

        local_release = now
        outstanding = [(a,b,rates) for a,b,rates in outstanding if b > install_start]
        # Identical native tile shapes repeat across K/N blocks.
        signature = (tile["rows"], tile["row_interval_cycles"], tuple(
            (a, n, tuple(r.items())) for a, n, r in tile["row_transfers"]))
        if signature not in shapes:
            shapes[signature] = row_windows(tile, caps)
        ii, windows = shapes[signature]
        row_span = (tile["rows"] - 1) * ii
        duration = tile["first_row_cycles"] + row_span
        ms, ks, ns = tile["offset_mkn"]
        tag = ms, ns
        # Fix the issue slot before launching the wave. Writes share one
        # ordered output service. A later K must read each row after its own
        # preceding write. Both row sequences are affine, so check both ends.
        write_offset = tile["first_write_offset"]
        now = max(now, last_write + tile["write_service_cycles"] - write_offset)
        if ks:
            first_previous, last_previous = output_writes[tag]
            read_offset = tile["psum_read_offset"]
            now = max(now, first_previous - read_offset, last_previous - read_offset - row_span)
        now = max(now, next_acc - tile["acc_offset"])
        start = earliest_start(now, windows, outstanding, caps)
        now = start
        next_acc = start + tile["acc_offset"] + row_span + tile["mxm_issue_interval"]
        output_wait += start - local_release
        first_write = start + write_offset
        last_write = first_write + row_span
        output_writes[tag] = first_write, last_write
        # Sweep starts and ends so future LW and later tiles see the same
        # aggregate service, including reads that follow the head issue window.
        changes = defaultdict(Counter)
        for left, right, rates in outstanding:
            changes[left].update(rates)
            changes[right].subtract(rates)
        for left, right, rates in windows:
            changes[start+left].update(rates)
            changes[start+right].subtract(rates)
        outstanding = []
        active = Counter()
        previous = None
        for at in sorted(changes):
            if previous is not None and active:
                outstanding.append((previous, at, dict(active)))
                for key, rate in active.items():
                    peaks[key] = max(peaks[key], rate)
            active.update(changes[at])
            active = +active
            previous = at
        if pending is None and change_index < len(weight_changes):
            target = weight_changes[change_index]
            if tiles[target]["weight_bytes"] > buffer_bytes:
                raise ValueError("unsupported_capacity: pending TSP weights exceed weight_buffer_bytes")
            pending = {"index": target, "remaining": Fraction(1)}
        # One future weight block can span several M tiles that reuse current B.
        load_window(start, start + duration, True)
        now += duration
        rows += duration
        timeline.append({**tile, "install_start": install_start, "install_end": local_release,
                         "install_tail_cycle": install_start + propagation if changed else None,
                         "pipeline_start": start, "issue_window_end": now, "pipeline_end": last_write,
                         "weight_load_stall_cycles": install_start - arrival,
                         "first_acc_cycle": start + tile["acc_offset"],
                         "first_psum_read_cycle": start + tile["psum_read_offset"] if ks else None,
                         "first_row_write_cycle": first_write,
                         "output_interlock_cycles": start - local_release,
                         "row_interval_cycles": ii})
    for index, tile in enumerate(timeline):
        if index in loads:
            tile["weight_load"] = loads[index]
    drain = last_write - now
    assert drain >= 0
    return {"total_cycles": last_write, "install_cycles": install, "row_service_cycles": rows,
            "weight_load_cycles": load_cycles, "weight_load_overlap_cycles": overlap,
            "weight_load_stall_cycles": stall,
            "weight_load_port_wait_cycles": stall - (load_cycles - overlap),
            "elapsed_stages": {"weight_load_stall": stall, "install": install, "row_service": rows,
                               "output_interlock": output_wait, "writeback_drain": drain},
            "first_row_write_cycle": timeline[0]["first_row_write_cycle"],
            "resources": {key: {"capacity_bpc": float(value), "peak_reserved_bpc": float(peaks[key])}
                          for key, value in caps.items()},
            "schedule": {"tiles": timeline, "weight_load_segments": segments,
                         "pending_weight_slots": 1, "weight_buffer_bytes": buffer_bytes,
                         "peak_pending_weight_bytes": max(tile["weight_bytes"] for tile in tiles)}}
