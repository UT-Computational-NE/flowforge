from flowforge.input.Components import Component
from flowforge.input.System import MultiSystem

UNITS = {"length": "m", "time": "s", "pressure": "pa", "massFlowRate": "kg/s",
         "power": "w", "temperature": "K"}

COMPONENTS = {
    "pipe": {
        "p1": {"R": 0.02, "L": 1.0, "n": 4, "theta": 0},
        "p2": {"R": 0.03, "L": 2.0, "n": 6, "theta": 0},
    }
}


def segment(order, mdot):
    return {
        "segment": {
            "order": [{"component": c} for c in order],
            "boundary_conditions": {
                "inlet_mdot": {"boundary_type": "DirichletBC", "surface": "inlet",
                               "variable": "mass_flow_rate", "value": mdot},
                "outlet_pressure": {"boundary_type": "DirichletBC", "surface": "outlet",
                                    "variable": "pressure", "value": 101325},
                "inlet_temperature": {"boundary_type": "DirichletBC", "surface": "inlet",
                                      "variable": "temperature", "value": 800},
            },
        },
        "fluid": "constant_flibe",
    }


def test_multisystem_builds_each_loop_from_its_own_dict():
    sysdicts = {"primary": segment(["p1"], 1.0), "secondary": segment(["p1", "p2"], 2.0)}
    multi = MultiSystem(Component.factory(COMPONENTS), sysdicts, UNITS)

    prim, sec = multi.getPrimarySystem, multi.getSecondarySystem
    assert multi.getTertiarySystem is None
    assert multi.systems == [prim, sec]
    assert len(prim.components) == 1
    assert len(sec.components) == 2

    # A component used by both loops is a separate instance in each
    assert prim.components[0] is not sec.components[0]
