from services.rsu_service import RSURelayService
from services.vehicle_service import VehicleNodeService


def test_vehicle_service_heartbeat():
    payload = VehicleNodeService(vehicle_id="v0", capability="low").heartbeat()
    assert payload["status"] == "ready"


def test_rsu_relay_marks_payload():
    relayed = RSURelayService().relay({"x": 1})
    assert relayed["relayed"] is True
