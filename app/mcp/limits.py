"""Datasheet limits verifier and risk mapper for `circuit-mcp`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from ..schemas import DiagnosticReport
from ..storage import write_model

RiskType = Literal["short_circuit", "overheating", "unsafe_voltage"]

# Baseline maximum ratings sourced from data/docs/*.pdf datasheets.
KNOWN_COMPONENT_SPECS: dict[str, dict[str, Any]] = {
    "led": {
        "max_current_ma": 20.0,
        "max_reverse_voltage_v": 5.0,
        "max_power_mw": 100.0,
        "typical_vf_v": 2.0,
        "source": "led_red_5mm_foryard.pdf",
    },
    "diode": {
        "max_current_ma": 1000.0,
        "max_reverse_voltage_v": 1000.0,
        "max_power_mw": 1000.0,
        "source": "1n4007_onsemi.pdf",
    },
    "1n4007": {
        "max_current_ma": 1000.0,
        "max_reverse_voltage_v": 1000.0,
        "max_power_mw": 1000.0,
        "source": "1n4007_onsemi.pdf",
    },
    "resistor": {
        "max_power_mw": 250.0,
        "max_voltage_v": 250.0,
        "source": "resistor_carbon_film_yageo_cfr.pdf",
    },
    "electrolytic_capacitor": {
        "max_reverse_voltage_v": 0.0,
        "max_voltage_v": 25.0,
        "source": "electrolytic_capacitor_vishay_142rhs.pdf",
    },
    "capacitor": {
        "max_voltage_v": 50.0,
    },
    "bc547": {
        "max_current_ma": 100.0,
        "max_vce_v": 45.0,
        "max_power_mw": 500.0,
        "pinout": "TO-92: 1=C, 2=B, 3=E",
        "source": "bc547_onsemi.pdf",
    },
    "bc548": {
        "max_current_ma": 100.0,
        "max_vce_v": 30.0,
        "max_power_mw": 500.0,
        "pinout": "TO-92: 1=C, 2=B, 3=E",
        "source": "bc547_onsemi.pdf",
    },
    "2n2222": {
        "max_current_ma": 600.0,
        "max_vce_v": 40.0,
        "max_power_mw": 625.0,
        "pinout": "TO-92: 1=E, 2=B, 3=C",
        "source": "2n2222_onsemi.pdf",
    },
    "2n3904": {
        "max_current_ma": 200.0,
        "max_vce_v": 40.0,
        "max_power_mw": 625.0,
        "pinout": "TO-92: 1=E, 2=B, 3=C",
        "source": "2n3904_onsemi.pdf",
    },
    "lm7805": {
        "max_input_v": 35.0,
        "output_v": 5.0,
        "max_current_ma": 1000.0,
        "source": "lm7805_onsemi.pdf",
    },
    "ams1117": {
        "max_input_v": 15.0,
        "max_current_ma": 1000.0,
        "source": "ams1117.pdf",
    },
    "lm317": {
        "max_input_v": 40.0,
        "max_current_ma": 1500.0,
        "source": "lm317_ti.pdf",
    },
    "ne555": {
        "max_voltage_v": 16.0,
        "max_current_ma": 200.0,
        "source": "ne555_ti.pdf",
    },
    "lm358": {
        "max_voltage_v": 32.0,
        "max_current_ma": 40.0,
        "source": "lm358_ti.pdf",
    },
    "atmega328p": {
        "max_voltage_v": 5.5,
        "max_pin_current_ma": 40.0,
        "source": "atmega328p_microchip.pdf",
    },
}

_SAFE_VOLTAGE_THRESHOLD_V = 24.0


def _resolve_spec(cid: str, ctype: str, component_specs: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if ctype in KNOWN_COMPONENT_SPECS:
        merged.update(KNOWN_COMPONENT_SPECS[ctype])
    if component_specs:
        by_type = component_specs.get(ctype)
        if isinstance(by_type, dict):
            merged.update(by_type)
        by_id = component_specs.get(cid)
        if isinstance(by_id, dict):
            merged.update(by_id)
    return merged


def apply_risks_to_report(
    report: DiagnosticReport,
    limit_result: dict[str, Any],
) -> DiagnosticReport:
    """Attach validated risks from `check_limits` into a DiagnosticReport."""
    risks: list[RiskType] = list(report.risks)
    for risk in limit_result.get("risks") or []:
        if risk in {"short_circuit", "overheating", "unsafe_voltage"} and risk not in risks:
            risks.append(risk)
    return report.model_copy(update={"risks": risks})


def check_limits(
    sim_results: dict[str, Any],
    component_specs: dict[str, Any] | None = None,
    *,
    report_path: str | None = None,
) -> dict[str, Any]:
    """Compare simulated node voltages, currents, and power against datasheet limits and return report risks."""
    anomalies: list[dict[str, Any]] = []
    risks: list[RiskType] = []
    missing_specs: list[dict[str, str]] = []

    def add_risk(risk: RiskType) -> None:
        if risk not in risks:
            risks.append(risk)

    # 1. Supply/wire short circuits
    for sc in sim_results.get("short_circuits") or []:
        cid = str(sc.get("component") or "board")
        anomalies.append({
            "component": cid,
            "issue": "short_circuit",
            "severity": "critical",
            "details": sc.get("details") or f"Короткое замыкание на {cid}.",
        })
        add_risk("short_circuit")

    # 2. Check node voltages against SELV safety limit (>24 V)
    node_voltages = sim_results.get("node_voltages") or {}
    for net_id, volts in node_voltages.items():
        if isinstance(volts, (int, float)) and abs(float(volts)) > _SAFE_VOLTAGE_THRESHOLD_V:
            anomalies.append({
                "component": str(net_id),
                "issue": "unsafe_voltage",
                "severity": "critical",
                "voltage_v": round(float(volts), 2),
                "limit_v": _SAFE_VOLTAGE_THRESHOLD_V,
                "details": f"Напряжение в узле {net_id} ({float(volts):.1f} В) превышает безопасный порог {_SAFE_VOLTAGE_THRESHOLD_V:.0f} В.",
            })
            add_risk("unsafe_voltage")

    # 3. Open pins mapped cleanly to components
    open_by_comp: dict[str, list[str]] = {}
    for item in sim_results.get("open_pins") or []:
        cid = str(item.get("component") or "")
        pin = str(item.get("pin") or "")
        if cid:
            open_by_comp.setdefault(cid, []).append(pin)

    # 4. Component-by-component electrical checks
    comp_states = sim_results.get("component_states") or {}
    for cid, state in comp_states.items():
        ctype = str(state.get("type") or "unknown").casefold()
        spec = _resolve_spec(cid, ctype, component_specs)
        i_ma = float(state.get("current_ma") or 0.0)
        p_mw = float(state.get("power_mw") or 0.0)
        v_drop = state.get("voltage_drop_v")
        mode = str(state.get("mode") or "")

        if cid in open_by_comp and ctype not in {"wire", "jumper"}:
            pins_str = ", ".join(open_by_comp[cid])
            anomalies.append({
                "component": cid,
                "type": ctype,
                "issue": "open_circuit",
                "severity": "warning",
                "pins": open_by_comp[cid],
                "details": f"Обрыв цепи: контакт {pins_str} компонента {cid} не подключён.",
            })

        if ctype in {"wire", "jumper", "fuse"}:
            if mode == "short_bridge" or i_ma >= 1500.0:
                if not any(a.get("issue") == "short_circuit" and a.get("component") == cid for a in anomalies):
                    anomalies.append({
                        "component": cid,
                        "type": ctype,
                        "issue": "short_circuit",
                        "severity": "critical",
                        "current_ma": i_ma,
                        "details": f"Короткое замыкание через {cid}: ток {i_ma:.0f} мА.",
                    })
                    add_risk("short_circuit")
            continue

        if ctype in {"dc_source", "ground"}:
            continue

        if ctype in {"led", "diode"}:
            v_ak = float(v_drop or 0.0)
            max_i = float(spec.get("max_current_ma", 20.0 if ctype == "led" else 1000.0))
            max_vr = float(spec.get("max_reverse_voltage_v", 5.0 if ctype == "led" else 1000.0))
            if mode == "reverse_biased" or v_ak < -0.5:
                details = (
                    f"Обратная полярность на {cid} (V_ak = {v_ak:.2f} В): компонент перевёрнут "
                    "(анод и катод поменяны местами)."
                )
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "reverse_polarity",
                    "severity": "error",
                    "v_ak": round(v_ak, 2),
                    "details": details,
                })
                if abs(v_ak) > max_vr:
                    add_risk("overheating")
            if i_ma > max_i:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overcurrent",
                    "severity": "critical",
                    "current_ma": i_ma,
                    "limit_ma": max_i,
                    "details": (
                        f"Превышение допустимого тока через {cid}: расчёт {i_ma:.1f} мА > {max_i:.1f} мА "
                        "(слишком малый или отсутствует токоограничивающий резистор; перегрузка и перегрев)."
                    ),
                })
                add_risk("overheating")

        elif ctype == "electrolytic_capacitor":
            v_cap = float(v_drop or 0.0)
            v_rating = float(state.get("voltage_rating_v") or spec.get("max_voltage_v", 25.0))
            if mode == "reverse_biased" or v_cap < -0.5:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "reverse_polarity",
                    "severity": "critical",
                    "voltage_v": round(v_cap, 2),
                    "details": (
                        f"Обратная полярность на электролитическом конденсаторе {cid} ({v_cap:.2f} В): "
                        "конденсатор перевёрнут, риск перегрева и разрыва корпуса."
                    ),
                })
                add_risk("overheating")
            elif abs(v_cap) > v_rating:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overvoltage",
                    "severity": "critical",
                    "voltage_v": round(v_cap, 2),
                    "limit_v": v_rating,
                    "details": f"Напряжение на {cid} ({v_cap:.1f} В) превышает номинал {v_rating:.0f} В.",
                })
                add_risk("overheating")

        elif ctype == "resistor":
            if mode == "missing_resistance":
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "missing_value",
                    "severity": "warning",
                    "details": f"Не указано сопротивление резистора {cid}.",
                })
            max_p = float(spec.get("max_power_mw", 250.0))
            if p_mw > max_p:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overheating",
                    "severity": "critical",
                    "power_mw": p_mw,
                    "limit_mw": max_p,
                    "details": (
                        f"Перегрузка резистора {cid} по мощности: {p_mw:.1f} мВт > {max_p:.0f} мВт (перегрев)."
                    ),
                })
                add_risk("overheating")

        elif ctype in {"bc547", "bc548", "2n2222", "2n3904", "transistor"}:
            max_ic = float(spec.get("max_current_ma", 100.0))
            max_vce = float(spec.get("max_vce_v", 40.0))
            max_p = float(spec.get("max_power_mw", 500.0))
            pinout_desc = spec.get("pinout", "C, B, E")
            v_ce = float(state.get("v_ce") or 0.0)
            if mode == "reverse_active_swapped":
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "pinout_swap",
                    "severity": "error",
                    "details": (
                        f"У транзистора {cid} ({ctype.upper()}) перепутаны коллектор и эмиттер "
                        f"(цоколёвка / распиновка: {pinout_desc})."
                    ),
                })
            if i_ma > max_ic or p_mw > max_p:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overcurrent",
                    "severity": "critical",
                    "current_ma": i_ma,
                    "limit_ma": max_ic,
                    "details": f"Превышение тока/мощности транзистора {cid}: {i_ma:.1f} мА (предел {max_ic:.0f} мА).",
                })
                add_risk("overheating")
            if abs(v_ce) > max_vce:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overvoltage",
                    "severity": "critical",
                    "voltage_v": round(v_ce, 2),
                    "limit_v": max_vce,
                    "details": f"Превышение V_CE на {cid}: {v_ce:.1f} В > {max_vce:.0f} В.",
                })
                add_risk("overheating")

        elif ctype in {"lm7805", "lm317", "ams1117"}:
            max_vin = float(spec.get("max_input_v", 15.0))
            v_in = float(state.get("v_in") or 0.0)
            if v_in > max_vin:
                anomalies.append({
                    "component": cid,
                    "type": ctype,
                    "issue": "overvoltage",
                    "severity": "critical",
                    "voltage_v": v_in,
                    "limit_v": max_vin,
                    "details": f"Входное напряжение {cid} ({v_in:.1f} В) превышает максимум {max_vin:.0f} В.",
                })
                add_risk("overheating")

        elif not spec:
            missing_specs.append({
                "component": cid,
                "type": ctype,
                "reason": "no_datasheet_specs",
            })

    summary_notes = [a["details"] for a in anomalies]
    result = {
        "status": "anomalies_found" if anomalies else "ok",
        "passed": len(anomalies) == 0,
        "anomalies": anomalies,
        "risks": risks,
        "missing_specs": missing_specs,
        "report_patch": {
            "risks": risks,
            "power_warning_required": bool(risks),
            "summary_notes": summary_notes,
        },
    }

    if report_path:
        path = Path(report_path)
        if path.is_file():
            existing = DiagnosticReport.model_validate_json(path.read_bytes())
            write_model(path, apply_risks_to_report(existing, result))
            result["report_updated"] = True

    return result
