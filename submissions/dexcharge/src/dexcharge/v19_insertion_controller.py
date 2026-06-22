from __future__ import annotations

from dataclasses import dataclass

from . import v19_names


@dataclass(frozen=True)
class V19ControllerSpec:
    name: str
    bridge_controller: str
    uses_tactile_alignment: bool
    description: str


CONTROLLER_SPECS = {
    v19_names.OPEN_LOOP: V19ControllerSpec(
        name=v19_names.OPEN_LOOP,
        bridge_controller="open_loop",
        uses_tactile_alignment=False,
        description="straight common nominal trajectory with common safety withdrawal only",
    ),
    v19_names.SENSOR_BLIND_ABLATION: V19ControllerSpec(
        name=v19_names.SENSOR_BLIND_ABLATION,
        bridge_controller="open_loop",
        uses_tactile_alignment=False,
        description="sensor-blind non-adaptive ablation; currently maps to the neutral open-loop bridge path",
    ),
    v19_names.TACTILE_PROBE: V19ControllerSpec(
        name=v19_names.TACTILE_PROBE,
        bridge_controller="tactile",
        uses_tactile_alignment=True,
        description="current tactile bridge path plus V19 strict evidence audit; true physical probe integration remains a Gate-R blocker if axis fails",
    ),
}
