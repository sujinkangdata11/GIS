import torch


class ExactGridSplitter:
    """
    이미지를 정확히 N×M 그리드로 분할하는 노드.
    모든 셀을 하나의 배치(IMAGE batch)로 반환하므로
    Image Save 노드 1개로 9장 한번에 저장 가능.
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

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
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
                cell = image[:, y0:y1, x0:x1, :]  # (B, cell_h, cell_w, C)
                cells.append(cell)

        # 모든 셀을 배치로 합치기 → (rows*cols, cell_h, cell_w, C)
        batch = torch.cat(cells, dim=0)

        return (batch,)


NODE_CLASS_MAPPINGS = {
    "ExactGridSplitter": ExactGridSplitter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ExactGridSplitter": "Exact Grid Splitter",
}
