import pytest
import torch

from unisupermimic_g1.visual.codec import GenCoordCodec
from unisupermimic_g1.visual.mdp import VisualParkourMdp
from unisupermimic_g1.visual.perception.analytic_depth import (
    AnalyticDepthCamera,
    DepthCameraConfig,
    cast_rays,
    cast_rays_to_boxes,
)
from unisupermimic_g1.visual.perception.depth_noise import DepthNoise, DepthNoiseConfig
from unisupermimic_g1.visual.perception.sensing import SensorHistory


def test_cast_rays_uses_optical_ray_distance():
    boxes = torch.tensor([[[2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]])
    origin = torch.tensor([[0.0, 0.0, 0.9]])
    directions = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])
    distance = cast_rays(origin, directions, boxes)
    assert torch.allclose(distance, torch.tensor([[1.5, 0.9]]))


def test_box_only_cast_leaves_ground_for_camera_image_composition():
    boxes = torch.tensor([[[2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]])
    origin = torch.tensor([[0.0, 0.0, 0.9]])
    directions = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])

    distance = cast_rays_to_boxes(origin, directions, boxes)

    assert torch.allclose(distance[:, :1], torch.tensor([[1.5]]))
    assert distance[0, 1].item() == 1000.0


class _SensorDepth:
    num_pixels = 1

    def __call__(self, aux, joints, terrain, noise):
        del joints, terrain, noise
        return aux[:, :1]


def _state(batch: int):
    return (
        torch.zeros(batch, 3),
        torch.eye(3).expand(batch, -1, -1).clone(),
        torch.zeros(batch, 3),
        torch.zeros(batch, 3),
        torch.zeros(batch, 29),
        torch.zeros(batch, 29),
    )


def test_goal_uses_current_direction_and_lagged_depth_pose():
    sensor = SensorHistory((3, 3))
    sensor.begin(torch.zeros(1, 7), torch.zeros(1, 29))
    for value in range(1, 5):
        sensor.advance(torch.full((1, 7), float(value)), torch.zeros(1, 29))
    sensor_aux, sensor_joint, noise = sensor.read()

    directions = torch.arange(6, dtype=torch.float32)[:, None].expand(-1, 15).clone()
    mdp = VisualParkourMdp(GenCoordCodec(29, torch.zeros(29)), directions, _SensorDepth())
    goal = mdp.goal(
        _state(1),
        {
            "f": torch.tensor([4]),
            "terrain_id": torch.zeros(1, dtype=torch.long),
            "camera_noise": noise,
            "sensor_aux": sensor_aux,
            "sensor_joint": sensor_joint,
        },
    )
    assert goal[0, -16].item() == 1.0
    assert torch.equal(goal[0, -15:], directions[4])


def test_enabled_depth_noise_changes_pixels():
    torch.manual_seed(11)
    depth = torch.ones(2, 12, 16)
    model = DepthNoise(
        DepthNoiseConfig(enabled=True, edge_shuffle=0.0, edge_dropout=0.0, hole_share=0.0),
        far=3.0,
        image_shape=(12, 16),
    )
    noisy = model(depth, torch.zeros(2))
    assert not torch.equal(noisy, depth)
    assert (noisy - depth).std().item() > 0.0


def test_analytic_camera_uses_selected_body_pose_contract():
    class SelectedPose:
        def __init__(self):
            self.indices = None

        def __call__(self, aux, joints):
            raise AssertionError("full-body FK should not run")

        def selected(self, aux, joints, indices):
            del joints
            self.indices = indices
            position = aux[:, None, :3]
            quaternion = aux.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(aux.shape[0], 1, 4)
            return position, quaternion

    pose = SelectedPose()
    camera = AnalyticDepthCamera(
        pose,
        torch.zeros(1, 1, 10),
        DepthCameraConfig(height=2, width=2, sees_robot=False),
    )
    aux = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    assert camera(aux, torch.zeros(1, 1), torch.zeros(1, dtype=torch.long)).shape == (1, 4)
    assert pose.indices == (0,)


def test_analytic_camera_materializes_mount_tilt_as_nonpersistent_buffer(monkeypatch):
    def body_pose(aux, joints):
        del joints
        position = aux[:, None, :3]
        quaternion = aux.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(aux.shape[0], 1, 4)
        return position, quaternion

    noise = DepthNoiseConfig(
        enabled=True,
        pixel_std=0.0,
        edge_shuffle=0.0,
        edge_dropout=0.0,
        hole_share=0.0,
    )
    camera = AnalyticDepthCamera(
        body_pose,
        torch.zeros(1, 1, 10),
        DepthCameraConfig(height=2, width=2, sees_robot=False, noise=noise),
    )
    assert camera.mount_tilt.device == camera.rays.device
    torch.testing.assert_close(camera.mount_tilt, torch.tensor(noise.mount_tilt))
    assert "mount_tilt" not in camera.state_dict()

    # A graph-safe forward must not materialize constants from Python/CPU values.
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("late tensor materialization")
        ),
    )
    output = camera(
        torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]),
        torch.zeros(1, 1),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, 7),
    )
    assert output.shape == (1, 4)


@pytest.mark.parametrize("start", [3, 6])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_selected_depth_preserves_vision_pixels_and_rng_position(start, device):
    def body_pose(aux, joints):
        del joints
        position = aux[:, None, :3]
        quaternion = aux.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(aux.shape[0], 1, 4)
        return position, quaternion

    noise = DepthNoiseConfig(enabled=True, hole_share=0.0)
    camera = AnalyticDepthCamera(
        body_pose,
        torch.tensor([[[2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]], device=device),
        DepthCameraConfig(height=4, width=5, sees_robot=False, noise=noise),
    )
    batch = 6
    aux = torch.zeros(batch, 7, device=device)
    aux[:, 2] = 1.0
    aux[:, 3] = 1.0
    joints = torch.zeros(batch, 1, device=device)
    terrain = torch.zeros(batch, dtype=torch.long, device=device)
    episode = torch.linspace(-0.5, 0.5, batch * 7, device=device).view(batch, 7)
    get_rng_state = torch.random.get_rng_state if device == "cpu" else torch.cuda.get_rng_state

    torch.manual_seed(1234)
    full = camera(aux, joints, terrain, episode)
    full_rng = get_rng_state()
    torch.manual_seed(1234)
    selected = camera.render_suffix(aux, joints, terrain, episode, start)
    selected_rng = get_rng_state()

    torch.testing.assert_close(selected, full[start:], rtol=0.0, atol=0.0)
    assert torch.equal(selected_rng, full_rng)
