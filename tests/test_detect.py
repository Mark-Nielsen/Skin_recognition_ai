from chseed.retrieval.detect import rank_boxes


def test_tiny_box_is_skipped_when_a_larger_exists():
    boxes = [[0, 0, 50, 50], [100, 100, 500, 400]]  # 0,25 % og 12 % af billedet
    assert rank_boxes(boxes, [0.48, 0.35], 1000, 1000) == [1, 0]


def test_highest_score_wins_among_normal_boxes_and_a_lone_tiny_box_is_kept():
    boxes = [[0, 0, 300, 300], [0, 0, 600, 600]]
    assert rank_boxes(boxes, [0.5, 0.4], 1000, 1000) == [0, 1]
    assert rank_boxes([[0, 0, 50, 50]], [0.3], 1000, 1000) == [0]
