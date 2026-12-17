import torch
from unisupermimic_parkour.terrain.boxes import footprint, height, padding_boxes, signed_distance


def test_box_signed_distance_and_ground_normal():
    box = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    points = torch.tensor([[[0.0, 0.0, 1.5], [0.0, 0.0, 0.6], [2.0, 0.0, 0.0]]])
    distance, normal = signed_distance(points, box[:, None].expand(-1, points.shape[1], -1))
    assert torch.allclose(distance, torch.tensor([[0.5, -0.4, 0.0]]))
    assert torch.allclose(normal[0, 1], torch.tensor([0.0, 0.0, 1.0]))


def test_footprint_and_height_ignore_padding():
    box = torch.tensor([[[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]])
    boxes = torch.cat((box, padding_boxes(1).unsqueeze(0)), dim=1)
    xy = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]])
    assert footprint(xy, boxes)[0, 0].tolist() == [True, False]
    assert torch.allclose(height(xy, boxes), torch.tensor([[1.0, 0.0]]))
