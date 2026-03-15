import torch


class ExactGridSplitter:
    """
    이미지를 정확히 N×M 그리드로 분할하는 노드.
    각 셀의 크기를 균일하게 맞추기 위해
    width/height 를 cols/rows 로 나눈 몫만큼만 사용하고
    나머지 픽셀은 버립니다 (크롭 방식).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "cols": ("INT", {"default": 3, "min": 1, "max": 16}),
                "rows": ("INT", {"default": 3, "min": 1, "max": 16}),
            }
        }

    # cols*rows 개의 IMAGE 출력
    RETURN_TYPES = tuple(["IMAGE"] * 9)
    RETURN_NAMES = tuple([f"cell_{i+1}" for i in range(9)])
    FUNCTION = "split"
    CATEGORY = "image/transform"

    def split(self, image: torch.Tensor, cols: int, rows: int):
        # image shape: (B, H, W, C)
        B, H, W, C = image.shape

        cell_h = H // rows
        cell_w = W // cols

        cells = []
        for r in range(rows):
            for c in range(cols):
                y0 = r * cell_h
                y1 = y0 + cell_h
                x0 = c * cell_w
                x1 = x0 + cell_w
                cell = image[:, y0:y1, x0:x1, :]
                cells.append(cell)

        # 9칸 고정 출력 — 모자라면 마지막 셀로 채움
        while len(cells) < 9:
            cells.append(cells[-1])

        return tuple(cells[:9])


NODE_CLASS_MAPPINGS = {
    "ExactGridSplitter": ExactGridSplitter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ExactGridSplitter": "Exact Grid Splitter",
}
