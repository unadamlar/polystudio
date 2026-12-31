"""Point selection on CPU, run by the image engine's Python."""
import sys
from io import BytesIO

from PIL import Image


def select(image, x, y, folder):
    if not folder:
        import cv2
        import numpy as np

        mask = np.zeros((image.height + 2, image.width + 2), dtype=np.uint8)
        flags = cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8) | 4
        cv2.floodFill(np.array(image), mask, (x, y), 0, (32,) * 3, (32,) * 3, flags)
        return Image.fromarray(mask[1:-1, 1:-1])

    import torch
    from transformers import SamModel, SamProcessor

    torch.set_num_threads(4)
    processor = SamProcessor.from_pretrained(folder, local_files_only=True)
    model = SamModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    inputs = processor(images=image, input_points=[[[x, y]]], return_tensors="pt")
    with torch.inference_mode():
        result = model(**inputs)
    masks = processor.image_processor.post_process_masks(
        result.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"])
    best = result.iou_scores[0, 0].argmax()
    return Image.fromarray(masks[0][0, best].byte().numpy() * 255)


if __name__ == "__main__":
    source = Image.open(BytesIO(sys.stdin.buffer.read())).convert("RGB")
    select(source, int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]).save(sys.stdout.buffer, "PNG")
