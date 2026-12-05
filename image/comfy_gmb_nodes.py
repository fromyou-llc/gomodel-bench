"""gomodel-bench helper node for ComfyUI: ends a graph by copying the decoded image to host memory as uint8
(the same end point as the Diffusers runner's PIL image), without PNG encoding or disk writes."""
import torch


class GMBHostImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "gomodel-bench"

    def run(self, images):
        host = (images.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        return {"ui": {"gmb_shape": [list(host.shape)]}}


NODE_CLASS_MAPPINGS = {"GMBHostImage": GMBHostImage}