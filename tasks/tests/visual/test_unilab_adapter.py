import torch

from unisupermimic_g1.visual.terrain.unilab import (
    UniLabTerrainBoxWriter,
    box_name,
    materialize_camera_scene,
    materialize_scene_xml,
    mocap_box_xml,
)


class FakeEntity:
    root_body_name = "parkour_box_00"
    name = "parkour_box_00"

    def __init__(self):
        self.sizes = None
        self.poses = None

    def bind_geom_size_write(self, **kwargs):
        del kwargs

    def bind_mocap_pose_write(self, body_name, **kwargs):
        assert body_name == self.root_body_name
        del kwargs

    def write_geom_size_to_sim(self, value, env_ids, **kwargs):
        self.sizes = (value, env_ids)
        del kwargs

    def write_mocap_pose_to_sim(self, value, env_ids, **kwargs):
        self.poses = (value, env_ids)
        del kwargs


def test_box_writer_uses_full_to_half_size_and_env_origin():
    entity = FakeEntity()
    writer = UniLabTerrainBoxWriter([entity])
    writer.bind()
    box = torch.tensor([[[1.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0]]])
    writer.place(box, torch.tensor([3]), torch.tensor([[10.0, 20.0, 0.0]]))
    assert torch.allclose(entity.sizes[0], torch.tensor([[[1.0, 2.0, 3.0]]]))
    assert entity.poses[0].tolist() == [[11.0, 22.0, 0.5, 1.0, 0.0, 0.0, 0.0]]


def test_box_xml_has_fixed_pool_names(tmp_path):
    xml = mocap_box_xml(2)
    assert box_name(0) in xml and box_name(1) in xml
    assert 'mocap="true"' in xml
    source = tmp_path / "base.xml"
    target = tmp_path / "parkour.xml"
    source.write_text("<mujoco><worldbody></worldbody></mujoco>")
    materialize_scene_xml(source, target, count=2)
    generated = target.read_text()
    assert generated.count("parkour_box_") == 4


def test_camera_scene_writes_radian_downward_pitch(tmp_path):
    robot = tmp_path / "robot.xml"
    scene = tmp_path / "scene.xml"
    robot.write_text('<mujoco><body name="torso_link"></body></mujoco>')
    scene.write_text('<mujoco><include file="robot.xml"/></mujoco>')
    output_scene, output_robot = materialize_camera_scene(
        scene,
        robot,
        tmp_path / "camera_scene.xml",
        tmp_path / "camera_robot.xml",
    )
    assert output_scene.exists()
    generated = output_robot.read_text()
    assert 'name="parkour_depth"' in generated
    assert 'euler="0.0 0.47123889803846897 0.0"' in generated


def test_camera_scene_can_hide_only_camera_body_geometries(tmp_path):
    import xml.etree.ElementTree as ET

    robot = tmp_path / "robot.xml"
    scene = tmp_path / "scene.xml"
    robot.write_text(
        '<mujoco><worldbody><body name="torso_link">'
        '<geom name="torso_visual" type="sphere" size="1"/>'
        '<body name="arm"><geom name="arm_visual" type="sphere" size="1"/></body>'
        "</body></worldbody></mujoco>"
    )
    scene.write_text('<mujoco><include file="robot.xml"/></mujoco>')

    _, output_robot = materialize_camera_scene(
        scene,
        robot,
        tmp_path / "camera_scene.xml",
        tmp_path / "camera_robot.xml",
        hide_camera_body_geoms=True,
        hidden_body_geoms=("arm",),
    )

    root = ET.fromstring(output_robot.read_text())
    torso = root.find(".//body[@name='torso_link']")
    arm = root.find(".//body[@name='arm']")
    assert torso is not None
    placeholder = torso.find("geom[@name='parkour_depth_mount_placeholder']")
    assert placeholder is not None and placeholder.get("size") == "0.000001"
    assert torso.find("geom[@name='torso_visual']") is None
    assert torso.find("camera[@name='parkour_depth']") is not None
    assert arm is not None and arm.find("geom[@name='arm_visual']") is None
