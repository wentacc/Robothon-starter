import mujoco

from dexcharge.v20_model import MODEL_PATH, touch_site_geometry_report


def test_v20_model_compiles_and_has_key_touch_sites():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert model.nsensor > 0
    report = touch_site_geometry_report()
    assert report["status"] == "PASS"
    assert report["key_touch_channel"] is True
