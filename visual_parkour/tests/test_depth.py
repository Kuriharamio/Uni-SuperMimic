import torch
from unisupermimic_parkour.codec import GenCoordCodec
from unisupermimic_parkour.mdp import VisualParkourMdp
from unisupermimic_parkour.perception.analytic_depth import cast_rays, cast_rays_to_boxes
from unisupermimic_parkour.perception.depth_noise import DepthNoise, DepthNoiseConfig
from unisupermimic_parkour.perception.sensing import SensorHistory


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
