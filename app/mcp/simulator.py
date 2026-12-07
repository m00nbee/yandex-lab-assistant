"""DC Nodal Analysis (MNA) and analytical fallback circuit simulator for `circuit-mcp`."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import ValidationError

from ..schemas import Component, Netlist

_GROUND_NAMES = {"0", "gnd", "ground", "minus", "vss", "rail_gnd"}
_POWER_NAMES = {"vcc", "vdd", "vin", "plus", "+5v", "5v", "+3.3v", "3.3v", "+12v", "12v", "rail_vcc"}
_WIRE_TYPES = {"wire", "jumper", "fuse"}
_BJT_NPN_TYPES = {"bc547", "bc548", "2n2222", "2n3904", "transistor"}
_REGULATOR_TYPES = {"lm7805", "lm317", "ams1117"}


def _choose_ground_node(net_names: list[str], sources: list[Component], pin_to_net: dict[str, str]) -> str:
    for src in sources:
        neg_pin = "-" if "-" in src.pins else (src.pins[-1] if src.pins else "")
        if neg_pin:
            net = pin_to_net.get(f"{src.id}.{neg_pin}")
            if net:
                return net
    for name in net_names:
        if name.casefold() in _GROUND_NAMES:
            return name
    return net_names[0] if net_names else "GND"


def _diode_params(comp: Component) -> tuple[float, float, float]:
    if comp.type == "led":
        vf = float(comp.params.get("forward_voltage_v", 2.0))
        return vf, 5.0, 1e7
    return float(comp.params.get("forward_voltage_v", 0.7)), 0.5, 1e7


def _map_bjt_pins(comp: Component) -> tuple[str, str, str]:
    pin_cf = {p.casefold(): p for p in comp.pins}
    c_pin = pin_cf.get("c") or (comp.pins[0] if len(comp.pins) >= 1 else "C")
    b_pin = pin_cf.get("b") or (comp.pins[1] if len(comp.pins) >= 2 else "B")
    e_pin = pin_cf.get("e") or (comp.pins[2] if len(comp.pins) >= 3 else "E")
    return c_pin, b_pin, e_pin


def _map_regulator_pins(comp: Component) -> tuple[str, str, str]:
    pin_cf = {p.casefold(): p for p in comp.pins}
    vin = pin_cf.get("in") or pin_cf.get("vin") or (comp.pins[0] if len(comp.pins) >= 1 else "IN")
    gnd = (
        pin_cf.get("gnd")
        or pin_cf.get("adj")
        or (comp.pins[1] if len(comp.pins) >= 2 else "GND")
    )
    vout = pin_cf.get("out") or pin_cf.get("vout") or (comp.pins[2] if len(comp.pins) >= 3 else "OUT")
    return vin, gnd, vout


def _analytical_fallback(
    netlist: Netlist,
    pin_to_net: dict[str, str],
    gnd_node: str,
) -> dict[str, float]:
    """Ohm's law / divider fallback used only when matrix solve fails."""
    voltages: dict[str, float] = {gnd_node: 0.0}
    sources = [c for c in netlist.components if c.type == "dc_source"]
    v_supply = float(sources[0].params.get("voltage_v", 5.0)) if sources else 0.0
    if sources:
        pos_pin = "+" if "+" in sources[0].pins else sources[0].pins[0]
        vcc_net = pin_to_net.get(f"{sources[0].id}.{pos_pin}")
        if vcc_net and vcc_net != gnd_node:
            voltages[vcc_net] = v_supply
    for net in netlist.nets:
        if net.id not in voltages:
            voltages[net.id] = 0.0
    return voltages


def simulate_circuit(netlist_json: dict[str, Any]) -> dict[str, Any]:
    """Solve DC node voltages, branch currents (mA), and power dissipation (mW) from a Netlist."""
    try:
        netlist = Netlist.model_validate(netlist_json)
    except ValidationError as exc:
        return {
            "status": "error",
            "solver_mode": "nodal_mna",
            "error": f"Некорректный формат Netlist: {exc.errors(include_url=False, include_context=False)}",
            "node_voltages": {},
            "branch_currents_ma": {},
            "power_mw": {},
            "component_states": {},
            "short_circuits": [],
            "open_pins": [],
            "warnings": [],
        }

    pin_to_net: dict[str, str] = {}
    net_pins_map: dict[str, list[str]] = {}
    for net in netlist.nets:
        net_pins_map[net.id] = list(net.pins)
        for pin in net.pins:
            pin_to_net[pin] = net.id

    open_pins: list[dict[str, str]] = []
    for comp in netlist.components:
        for pin in comp.pins:
            full_pin = f"{comp.id}.{pin}"
            if full_pin not in pin_to_net:
                syn_net = f"NC_{comp.id}_{pin}"
                pin_to_net[full_pin] = syn_net
                net_pins_map[syn_net] = [full_pin]
                open_pins.append({
                    "pin": full_pin,
                    "component": comp.id,
                    "net": syn_net,
                    "reason": "unconnected_pin",
                })
            else:
                net_id = pin_to_net[full_pin]
                peers = net_pins_map.get(net_id, [])
                if net_id.upper().startswith("NC_") or (
                    len(peers) == 1 and net_id.casefold() not in (_GROUND_NAMES | _POWER_NAMES)
                ):
                    open_pins.append({
                        "pin": full_pin,
                        "component": comp.id,
                        "net": net_id,
                        "reason": "floating_net",
                    })

    all_nets = list(dict.fromkeys([*net_pins_map.keys()]))
    if not all_nets:
        return {
            "status": "incomplete",
            "solver_mode": "nodal_mna",
            "ground_node": "GND",
            "node_voltages": {},
            "branch_currents_ma": {},
            "power_mw": {},
            "component_states": {},
            "short_circuits": [],
            "open_pins": open_pins,
            "warnings": ["В Netlist отсутствуют электрические узлы."],
        }

    sources = [c for c in netlist.components if c.type == "dc_source"]
    gnd_node = _choose_ground_node(all_nets, sources, pin_to_net)
    unknown_nodes = [n for n in all_nets if n != gnd_node]
    node_idx = {name: i for i, name in enumerate(unknown_nodes)}

    warnings: list[str] = []
    if not sources:
        warnings.append("В схеме не найден источник питания (dc_source); расчёт выполнен при нулевом напряжении.")

    short_circuits: list[dict[str, Any]] = []
    source_rail_pairs: list[tuple[str, str]] = []
    for src in sources:
        pos_pin = "+" if "+" in src.pins else src.pins[0]
        neg_pin = "-" if "-" in src.pins else (src.pins[1] if len(src.pins) > 1 else src.pins[0])
        p_net = pin_to_net[f"{src.id}.{pos_pin}"]
        n_net = pin_to_net[f"{src.id}.{neg_pin}"]
        source_rail_pairs.append((p_net, n_net))
        if p_net == n_net:
            short_circuits.append({
                "kind": "direct_source_short",
                "component": src.id,
                "nets": [p_net],
                "details": f"Плюсовой и минусовой выводы источника {src.id} соединены в одном узле {p_net}.",
            })

    # Detect low-impedance jumper/wire/fuse paths bridging source rails directly.
    adj_low_z: dict[str, list[tuple[str, str]]] = {}
    for comp in netlist.components:
        if comp.type in _WIRE_TYPES or (comp.type in {"switch", "button"} and comp.params.get("closed", 1.0) >= 0.5):
            if len(comp.pins) >= 2:
                n1 = pin_to_net[f"{comp.id}.{comp.pins[0]}"]
                n2 = pin_to_net[f"{comp.id}.{comp.pins[1]}"]
                adj_low_z.setdefault(n1, []).append((n2, comp.id))
                adj_low_z.setdefault(n2, []).append((n1, comp.id))

    for p_net, n_net in source_rail_pairs:
        if p_net == n_net:
            continue
        queue: list[tuple[str, list[str]]] = [(p_net, [])]
        visited = {p_net}
        while queue:
            cur, via = queue.pop(0)
            if cur == n_net and via:
                short_circuits.append({
                    "kind": "rail_short_bridge",
                    "component": via[0] if len(via) == 1 else ", ".join(via),
                    "components": via,
                    "nets": [p_net, n_net],
                    "details": f"Перемычка ({', '.join(via)}) напрямую замыкает шины {p_net} и {n_net}.",
                })
                break
            for nxt, cid in adj_low_z.get(cur, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, [*via, cid]))

    missing_resistors: set[str] = set()
    for comp in netlist.components:
        if comp.type == "resistor" and comp.params.get("resistance_ohm") is None:
            missing_resistors.add(comp.id)
            warnings.append(f"У резистора {comp.id} не указан номинал resistance_ohm.")

    n_var = len(unknown_nodes)
    voltages_vec = np.zeros(n_var, dtype=np.float64)
    solver_mode = "nodal_mna"

    def _v(net_name: str, vec: np.ndarray) -> float:
        idx = node_idx.get(net_name)
        return float(vec[idx]) if idx is not None else 0.0

    def _stamp_conductance(g_mat: np.ndarray, n1: str, n2: str, g: float) -> None:
        i1 = node_idx.get(n1)
        i2 = node_idx.get(n2)
        if i1 is not None:
            g_mat[i1, i1] += g
        if i2 is not None:
            g_mat[i2, i2] += g
        if i1 is not None and i2 is not None:
            g_mat[i1, i2] -= g
            g_mat[i2, i1] -= g

    def _stamp_current(b_vec: np.ndarray, n_from: str, n_to: str, current_a: float) -> None:
        """Stamp current flowing from n_from -> n_to (subtract leaving current at n_from, add at n_to)."""
        i_from = node_idx.get(n_from)
        i_to = node_idx.get(n_to)
        if i_from is not None:
            b_vec[i_from] -= current_a
        if i_to is not None:
            b_vec[i_to] += current_a

    if n_var > 0:
        for iteration in range(45):
            g_mat = np.zeros((n_var, n_var), dtype=np.float64)
            b_vec = np.zeros(n_var, dtype=np.float64)
            # Tiny Gmin shunt ensures floating / NC subcircuits remain nonsingular.
            for idx in range(n_var):
                g_mat[idx, idx] += 1e-9

            for comp in netlist.components:
                pins = comp.pins
                if len(pins) < 2 and comp.type not in {"ground"}:
                    continue

                if comp.type == "dc_source":
                    pos_pin = "+" if "+" in pins else pins[0]
                    neg_pin = "-" if "-" in pins else pins[1]
                    np_net = pin_to_net[f"{comp.id}.{pos_pin}"]
                    nn_net = pin_to_net[f"{comp.id}.{neg_pin}"]
                    if np_net == nn_net:
                        continue
                    v_nom = float(comp.params.get("voltage_v", 5.0))
                    r_src = max(0.01, float(comp.params.get("internal_resistance_ohm", 0.02)))
                    g_src = 1.0 / r_src
                    _stamp_conductance(g_mat, np_net, nn_net, g_src)
                    # Norton source pushing +V_nom/R_src into pos terminal:
                    _stamp_current(b_vec, nn_net, np_net, v_nom * g_src)

                elif comp.type == "resistor":
                    n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
                    n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
                    r_val = comp.params.get("resistance_ohm")
                    if r_val is None or r_val < 0:
                        r_eff = 1e7
                    elif r_val == 0:
                        r_eff = 0.03
                    else:
                        r_eff = float(r_val)
                    _stamp_conductance(g_mat, n1, n2, 1.0 / r_eff)

                elif comp.type in _WIRE_TYPES:
                    n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
                    n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
                    _stamp_conductance(g_mat, n1, n2, 1.0 / 0.03)

                elif comp.type in {"switch", "button"}:
                    n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
                    n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
                    closed = comp.params.get("closed", 1.0) >= 0.5
                    _stamp_conductance(g_mat, n1, n2, 1.0 / (0.05 if closed else 1e8))

                elif comp.type in {"potentiometer"}:
                    r_tot = max(1.0, float(comp.params.get("resistance_ohm", 10_000.0)))
                    if len(pins) >= 3:
                        n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
                        n_wiper = pin_to_net[f"{comp.id}.{pins[1]}"]
                        n2 = pin_to_net[f"{comp.id}.{pins[2]}"]
                        ratio = min(0.99, max(0.01, float(comp.params.get("wiper_ratio", 0.5))))
                        _stamp_conductance(g_mat, n1, n_wiper, 1.0 / (r_tot * ratio))
                        _stamp_conductance(g_mat, n_wiper, n2, 1.0 / (r_tot * (1.0 - ratio)))
                    else:
                        n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
                        n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
                        _stamp_conductance(g_mat, n1, n2, 1.0 / (r_tot * 0.5))

                elif comp.type in {"capacitor", "electrolytic_capacitor"}:
                    pos_pin = "+" if "+" in pins else pins[0]
                    neg_pin = "-" if "-" in pins else pins[1]
                    n1 = pin_to_net[f"{comp.id}.{pos_pin}"]
                    n2 = pin_to_net[f"{comp.id}.{neg_pin}"]
                    # Steady-state DC open circuit with slight insulation leakage.
                    _stamp_conductance(g_mat, n1, n2, 1.0 / 1e7)

                elif comp.type in {"led", "diode"}:
                    a_pin = "A" if "A" in pins else pins[0]
                    k_pin = "K" if "K" in pins else pins[1]
                    na = pin_to_net[f"{comp.id}.{a_pin}"]
                    nk = pin_to_net[f"{comp.id}.{k_pin}"]
                    vf, r_on, r_rev = _diode_params(comp)
                    v_ak = _v(na, voltages_vec) - _v(nk, voltages_vec)
                    if v_ak >= vf - 0.05:
                        g_on = 1.0 / r_on
                        _stamp_conductance(g_mat, na, nk, g_on)
                        # Diode branch leaving A -> K is (V_A - V_K - Vf) / R_on -> RHS moves +Vf/R_on at A, -Vf/R_on at K
                        _stamp_current(b_vec, nk, na, vf * g_on)
                    else:
                        _stamp_conductance(g_mat, na, nk, 1.0 / r_rev)

                elif comp.type in _BJT_NPN_TYPES:
                    c_pin, b_pin, e_pin = _map_bjt_pins(comp)
                    nc = pin_to_net[f"{comp.id}.{c_pin}"]
                    nb = pin_to_net[f"{comp.id}.{b_pin}"]
                    ne = pin_to_net[f"{comp.id}.{e_pin}"]
                    vb = _v(nb, voltages_vec)
                    ve = _v(ne, voltages_vec)
                    vc = _v(nc, voltages_vec)
                    vbe = vb - ve
                    vbc = vb - vc
                    vce = vc - ve

                    # Base-Emitter junction
                    v_junc = 0.68
                    if vbe >= v_junc - 0.05:
                        g_be = 1.0 / 25.0
                        _stamp_conductance(g_mat, nb, ne, g_be)
                        _stamp_current(b_vec, ne, nb, v_junc * g_be)
                        i_b = max(0.0, (vbe - v_junc) * g_be)
                    else:
                        _stamp_conductance(g_mat, nb, ne, 1.0 / 1e7)
                        i_b = 0.0

                    # Base-Collector junction (clamps base when C is shorted to GND or deep saturation)
                    if vbc >= v_junc - 0.05:
                        g_bc = 1.0 / 25.0
                        _stamp_conductance(g_mat, nb, nc, g_bc)
                        _stamp_current(b_vec, nc, nb, v_junc * g_bc)
                    else:
                        _stamp_conductance(g_mat, nb, nc, 1.0 / 1e7)

                    # Controlled Collector-Emitter conduction (active / saturation only when V_C >= V_E)
                    beta = float(comp.params.get("beta", 120.0))
                    if i_b > 1e-6 and vce > 0.05 and vbe >= v_junc - 0.05:
                        i_c_target = beta * i_b
                        # Passive conductance clamp preventing V_C dropping below V_E + Vce_sat (~0.2 V)
                        v_ce_sat = 0.20
                        if vce <= v_ce_sat + 0.05:
                            g_ce = i_c_target / max(0.25, vce)
                            _stamp_conductance(g_mat, nc, ne, min(g_ce, 0.5))
                        else:
                            i_ce_max = (vce - v_ce_sat) / 2.0
                            i_ce = min(i_c_target, max(0.0, i_ce_max))
                            _stamp_current(b_vec, nc, ne, i_ce)
                            _stamp_conductance(g_mat, nc, ne, 1e-5)
                    else:
                        _stamp_conductance(g_mat, nc, ne, 1e-7)

                elif comp.type in _REGULATOR_TYPES:
                    vin_p, gnd_p, vout_p = _map_regulator_pins(comp)
                    n_in = pin_to_net[f"{comp.id}.{vin_p}"]
                    n_g = pin_to_net[f"{comp.id}.{gnd_p}"]
                    n_out = pin_to_net[f"{comp.id}.{vout_p}"]
                    target_v = 5.0 if comp.type == "lm7805" else (3.3 if comp.type == "ams1117" else float(comp.params.get("voltage_v", 3.3)))
                    dropout = 2.0 if comp.type in {"lm7805", "lm317"} else 1.1
                    v_in = _v(n_in, voltages_vec) - _v(n_g, voltages_vec)
                    if v_in > 1.2:
                        reg_v = max(0.0, min(target_v, v_in - dropout))
                        g_reg = 1.0 / 0.2
                        _stamp_conductance(g_mat, n_out, n_g, g_reg)
                        _stamp_current(b_vec, n_g, n_out, reg_v * g_reg)
                        _stamp_conductance(g_mat, n_in, n_g, 1.0 / 250.0)
                    else:
                        _stamp_conductance(g_mat, n_in, n_g, 1.0 / 1e5)
                        _stamp_conductance(g_mat, n_out, n_g, 1.0 / 1e5)

                else:
                    # Unknown IC or module: stamp safe high-impedance bleeders between consecutive pins.
                    for p_a, p_b in zip(pins, pins[1:]):
                        _stamp_conductance(
                            g_mat,
                            pin_to_net[f"{comp.id}.{p_a}"],
                            pin_to_net[f"{comp.id}.{p_b}"],
                            1.0 / 1e5,
                        )

            try:
                solved = np.linalg.solve(g_mat, b_vec)
                if not np.all(np.isfinite(solved)):
                    raise np.linalg.LinAlgError("Non-finite solution")
            except np.linalg.LinAlgError:
                fallback_map = _analytical_fallback(netlist, pin_to_net, gnd_node)
                voltages_vec = np.array([fallback_map.get(n, 0.0) for n in unknown_nodes], dtype=np.float64)
                solver_mode = "analytical_fallback"
                break

            # Smooth damping suppresses flip-flop oscillations near threshold knees.
            next_vec = 0.5 * solved + 0.5 * voltages_vec if iteration >= 5 else solved
            delta = float(np.max(np.abs(next_vec - voltages_vec)))
            voltages_vec = next_vec
            if delta < 1e-4 and iteration >= 3:
                break

    node_voltages: dict[str, float] = {gnd_node: 0.0}
    for idx, name in enumerate(unknown_nodes):
        node_voltages[name] = round(float(voltages_vec[idx]), 4)

    branch_currents_ma: dict[str, float] = {}
    power_mw: dict[str, float] = {}
    component_states: dict[str, dict[str, Any]] = {}

    for comp in netlist.components:
        pins = comp.pins
        if len(pins) < 2:
            component_states[comp.id] = {"type": comp.type, "mode": "single_pin"}
            continue

        if comp.type == "dc_source":
            pos_pin = "+" if "+" in pins else pins[0]
            neg_pin = "-" if "-" in pins else pins[1]
            np_net = pin_to_net[f"{comp.id}.{pos_pin}"]
            nn_net = pin_to_net[f"{comp.id}.{neg_pin}"]
            v_nom = float(comp.params.get("voltage_v", 5.0))
            r_src = max(0.01, float(comp.params.get("internal_resistance_ohm", 0.02)))
            v_diff = node_voltages[np_net] - node_voltages[nn_net]
            i_a = (v_nom / r_src) if np_net == nn_net else max(0.0, (v_nom - v_diff) / r_src)
            # If wired in bridge or open, cap display meaningfully.
            i_ma = round(i_a * 1000.0, 2)
            p_mw = round(abs(v_diff * i_a) * 1000.0, 2)
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            component_states[comp.id] = {
                "type": comp.type,
                "voltage_v": v_nom,
                "terminal_voltage_v": round(v_diff, 3),
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {pos_pin: np_net, neg_pin: nn_net},
                "mode": "shorted" if np_net == nn_net else "supplying",
            }

        elif comp.type == "resistor":
            n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
            n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
            v_drop = node_voltages[n1] - node_voltages[n2]
            r_val = comp.params.get("resistance_ohm")
            if r_val is None or r_val < 0:
                i_ma = 0.0
                p_mw = 0.0
                mode = "missing_resistance"
            else:
                r_eff = 0.03 if r_val == 0 else float(r_val)
                i_a = v_drop / r_eff
                i_ma = round(abs(i_a) * 1000.0, 2)
                p_mw = round(abs(v_drop * i_a) * 1000.0, 2)
                mode = "conducting" if i_ma > 0.01 else "idle"
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            component_states[comp.id] = {
                "type": comp.type,
                "resistance_ohm": float(r_val) if r_val is not None else None,
                "voltage_drop_v": round(v_drop, 3),
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {pins[0]: n1, pins[1]: n2},
                "mode": mode,
            }

        elif comp.type in _WIRE_TYPES or comp.type in {"switch", "button"}:
            n1 = pin_to_net[f"{comp.id}.{pins[0]}"]
            n2 = pin_to_net[f"{comp.id}.{pins[1]}"]
            v_drop = node_voltages[n1] - node_voltages[n2]
            closed = comp.type in _WIRE_TYPES or comp.params.get("closed", 1.0) >= 0.5
            r_eff = 0.03 if comp.type in _WIRE_TYPES else (0.05 if closed else 1e8)
            i_a = v_drop / r_eff
            i_ma = round(abs(i_a) * 1000.0, 2)
            p_mw = round(abs(v_drop * i_a) * 1000.0, 2)
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            component_states[comp.id] = {
                "type": comp.type,
                "voltage_drop_v": round(v_drop, 3),
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {pins[0]: n1, pins[1]: n2},
                "mode": "open" if not closed else ("short_bridge" if i_ma >= 1500.0 else "conducting"),
            }

        elif comp.type in {"capacitor", "electrolytic_capacitor"}:
            pos_pin = "+" if "+" in pins else pins[0]
            neg_pin = "-" if "-" in pins else pins[1]
            n1 = pin_to_net[f"{comp.id}.{pos_pin}"]
            n2 = pin_to_net[f"{comp.id}.{neg_pin}"]
            v_drop = node_voltages[n1] - node_voltages[n2]
            i_ma = round(abs(v_drop / 1e7) * 1000.0, 4)
            p_mw = round(abs(v_drop * (v_drop / 1e7)) * 1000.0, 4)
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            mode = (
                "reverse_biased"
                if comp.type == "electrolytic_capacitor" and v_drop < -0.5
                else "charged_dc_open"
            )
            component_states[comp.id] = {
                "type": comp.type,
                "voltage_drop_v": round(v_drop, 3),
                "voltage_rating_v": comp.params.get("voltage_rating_v"),
                "capacitance_uf": comp.params.get("capacitance_uf"),
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {pos_pin: n1, neg_pin: n2},
                "mode": mode,
            }

        elif comp.type in {"led", "diode"}:
            a_pin = "A" if "A" in pins else pins[0]
            k_pin = "K" if "K" in pins else pins[1]
            na = pin_to_net[f"{comp.id}.{a_pin}"]
            nk = pin_to_net[f"{comp.id}.{k_pin}"]
            v_ak = node_voltages[na] - node_voltages[nk]
            vf, r_on, r_rev = _diode_params(comp)
            is_open = na.upper().startswith("NC_") or nk.upper().startswith("NC_")
            if is_open:
                i_a = 0.0
                mode = "open_circuit"
            elif v_ak >= vf - 0.05:
                i_a = max(0.0, (v_ak - vf) / r_on)
                mode = "forward"
            elif v_ak < -0.5:
                i_a = v_ak / r_rev
                mode = "reverse_biased"
            else:
                i_a = 0.0
                mode = "cutoff"
            i_ma = round(abs(i_a) * 1000.0, 2)
            p_mw = round(abs(v_ak * i_a) * 1000.0, 2)
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            component_states[comp.id] = {
                "type": comp.type,
                "voltage_drop_v": round(v_ak, 3),
                "forward_voltage_v": vf,
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {a_pin: na, k_pin: nk},
                "mode": mode,
            }

        elif comp.type in _BJT_NPN_TYPES:
            c_pin, b_pin, e_pin = _map_bjt_pins(comp)
            nc = pin_to_net[f"{comp.id}.{c_pin}"]
            nb = pin_to_net[f"{comp.id}.{b_pin}"]
            ne = pin_to_net[f"{comp.id}.{e_pin}"]
            vc = node_voltages[nc]
            vb = node_voltages[nb]
            ve = node_voltages[ne]
            vbe = vb - ve
            vbc = vb - vc
            vce = vc - ve

            i_b_a = max(0.0, (vbe - 0.68) / 25.0) if vbe >= 0.68 else 0.0
            i_bc_a = max(0.0, (vbc - 0.68) / 25.0) if vbc >= 0.68 else 0.0
            beta = float(comp.params.get("beta", 120.0))
            if i_b_a > 1e-6 and vce > 0.05:
                i_c_a = min(beta * i_b_a, max(0.0, (vce - 0.20) / 2.0))
                mode = "saturated" if vce <= 0.35 else "active"
            elif i_bc_a > 1e-5 and (vce < -0.05 or nc == gnd_node):
                i_c_a = 0.0
                mode = "reverse_active_swapped"
            else:
                i_c_a = 0.0
                mode = "cutoff"

            i_ma = round((i_c_a + i_bc_a) * 1000.0, 2)
            p_mw = round(abs(vce * i_c_a + vbe * i_b_a + vbc * i_bc_a) * 1000.0, 2)
            branch_currents_ma[comp.id] = i_ma
            power_mw[comp.id] = p_mw
            component_states[comp.id] = {
                "type": comp.type,
                "v_c": round(vc, 3),
                "v_b": round(vb, 3),
                "v_e": round(ve, 3),
                "v_ce": round(vce, 3),
                "v_be": round(vbe, 3),
                "v_bc": round(vbc, 3),
                "base_current_ma": round((i_b_a + i_bc_a) * 1000.0, 3),
                "current_ma": i_ma,
                "power_mw": p_mw,
                "nets": {c_pin: nc, b_pin: nb, e_pin: ne},
                "mode": mode,
            }

        elif comp.type in _REGULATOR_TYPES:
            vin_p, gnd_p, vout_p = _map_regulator_pins(comp)
            n_in = pin_to_net[f"{comp.id}.{vin_p}"]
            n_g = pin_to_net[f"{comp.id}.{gnd_p}"]
            n_out = pin_to_net[f"{comp.id}.{vout_p}"]
            v_in = round(node_voltages[n_in] - node_voltages[n_g], 3)
            v_out = round(node_voltages[n_out] - node_voltages[n_g], 3)
            i_in_ma = round(abs(v_in / 250.0) * 1000.0, 2)
            branch_currents_ma[comp.id] = i_in_ma
            power_mw[comp.id] = round(abs((v_in - v_out) * (i_in_ma / 1000.0)) * 1000.0, 2)
            component_states[comp.id] = {
                "type": comp.type,
                "v_in": v_in,
                "v_out": v_out,
                "current_ma": i_in_ma,
                "power_mw": power_mw[comp.id],
                "nets": {vin_p: n_in, gnd_p: n_g, vout_p: n_out},
                "mode": "regulating" if v_in > 1.2 else "undervoltage",
            }

        else:
            pin_nets = {p: pin_to_net[f"{comp.id}.{p}"] for p in pins}
            net_vals = [node_voltages[n] for n in pin_nets.values()]
            v_span = (max(net_vals) - min(net_vals)) if net_vals else 0.0
            branch_currents_ma[comp.id] = 0.0
            power_mw[comp.id] = 0.0
            component_states[comp.id] = {
                "type": comp.type,
                "voltage_span_v": round(v_span, 3),
                "current_ma": 0.0,
                "power_mw": 0.0,
                "nets": pin_nets,
                "mode": "unknown_ic",
            }

    status = "incomplete" if (missing_resistors and not short_circuits) else "ok"
    return {
        "status": status,
        "solver_mode": solver_mode,
        "ground_node": gnd_node,
        "node_voltages": node_voltages,
        "branch_currents_ma": branch_currents_ma,
        "power_mw": power_mw,
        "component_states": component_states,
        "short_circuits": short_circuits,
        "open_pins": open_pins,
        "warnings": warnings,
    }
