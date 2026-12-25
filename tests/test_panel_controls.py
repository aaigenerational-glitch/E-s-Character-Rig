"""CEP panel Hair Physics / Animate controls (queue item 4).

The physics tab used to be text-only ("go hunt the sliders on
CTRL_MASTER") and the Animate tab did not exist, while rig.py
already shipped wind presets + master trims as data. These tests
pin the panel to the rig: tab order, preset parity with
rig.WIND_PRESETS, every control name the panel sends exists in
rig.py's CTRL_MASTER controls, presets never touch direction/seed
(manual override wins), and the host setter refuses half-applies.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT = os.path.join(ROOT, "AE", "cep-extension", "client")
HOST = os.path.join(ROOT, "AE", "cep-extension", "host",
                    "CharSplit_Host.jsx")


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def test_tab_order_includes_animate():
    html = _read(os.path.join(CLIENT, "index.html"))
    tabs = re.findall(r'data-tab="(\w+)"', html)
    assert tabs == ["cut", "clean", "rig", "physics", "animate", "qa"], tabs
    panels = re.findall(r'data-panel="(\w+)"', html)
    assert panels == tabs, panels


def test_panel_presets_match_rig():
    from amvcharsplit.rig import WIND_PRESETS
    js = _read(os.path.join(CLIENT, "main.js"))
    block = js.split("var PRESETS = {", 1)[1].split("};", 1)[0]
    for name, preset in WIND_PRESETS.items():
        m = re.search(r'"%s": \{([^}]*)\}' % name, block)
        assert m, f"preset {name} missing from panel"
        got = {k: int(v) for k, v in
               re.findall(r'"([^"]+)": (\d+)', m.group(1))}
        assert got == preset, (name, got, preset)
        # manual override: presets never set direction or seed
        assert "Wind Direction" not in got and "Wind Seed" not in got


def test_panel_control_names_exist_in_rig():
    rig_src = _read(os.path.join(ROOT, "amvcharsplit", "rig.py"))
    rig_controls = set(re.findall(r'"name": "([^"]+)"', rig_src))
    js = _read(os.path.join(CLIENT, "main.js"))
    sent = set(re.findall(r'"((?:Wind|Master|Hair|Idle)[^"]*)":', js))
    sent.discard("Windy")  # preset name, not a control
    assert sent, "panel sends no controls"
    missing = sent - rig_controls
    assert not missing, f"panel sends controls rig never creates: {missing}"
    for needed in ("Wind Direction", "Wind Strength", "Wind Gust",
                   "Wind Turbulence", "Wind Seed", "Master Amp",
                   "Master Freq", "Master Delay", "Hair Physics"):
        assert needed in sent, needed


def test_host_setter_refuses_half_apply():
    host = _read(HOST)
    assert "function csSetControls" in host
    body = host.split("function csSetControls", 1)[1]
    # resolves every effect before applying any value
    assert body.index("ctrl.effect(name)") < body.index("setValue")
    assert "No CTRL_MASTER" in body
    assert "has no '" in body


if __name__ == "__main__":
    test_tab_order_includes_animate()
    test_panel_presets_match_rig()
    test_panel_control_names_exist_in_rig()
    test_host_setter_refuses_half_apply()
    print("test_panel_controls: 4 passed")
